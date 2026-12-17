"""Доп-задание: параметроэкономное дообучение (LoRA вручную).
Обучаются только матрицы LoRA (r=8) в query/value внимания + голова классификации.
Запуск: python src/train_ner_lora.py --model rubert --epochs 5
"""
import argparse, copy, json, random, sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_scheduler

sys.path.insert(0, str(Path(__file__).parent))
from train_ner import NERData, collate, token_weights, run_epoch, predict_words, MODELS
from metrics import evaluate, bootstrap_ci, print_report


class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale


def add_lora(model, r=8, alpha=16):
    for p in model.bert.parameters():
        p.requires_grad_(False)
    n = 0
    for layer in model.bert.encoder.layer:
        for name in ("query", "value"):
            setattr(layer.attention.self, name,
                    LoRALinear(getattr(layer.attention.self, name), r, alpha))
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, default="rubert")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)  # у LoRA выше обычного
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name, _ = MODELS[args.model]

    corpus = json.loads(Path("data/corpus.json").read_text(encoding="utf-8"))
    label2id = {"O": 0}
    for lb in corpus["meta"]["labels"]:
        label2id["B-" + lb] = len(label2id)
        label2id["I-" + lb] = len(label2id)
    id2label = {v: k for k, v in label2id.items()}

    by_split = {s: [r for r in corpus["records"] if r["split"] == s]
                for s in ("train", "val", "test")}
    tok = AutoTokenizer.from_pretrained(model_name)
    train_data = NERData(by_split["train"], tok, label2id)
    val_data = NERData(by_split["val"], tok, label2id)
    test_data = NERData(by_split["test"], tok, label2id)

    gen = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(train_data, batch_size=args.batch, shuffle=True,
                        collate_fn=lambda b: collate(b, tok.pad_token_id),
                        generator=gen)
    model = AutoModelForTokenClassification.from_pretrained(
        model_name, num_labels=len(label2id),
        id2label=id2label, label2id=label2id).to(device)
    n_lora = add_lora(model, r=8, alpha=16)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"LoRA-модулей: {n_lora}; обучается {trainable:,} из {total:,} "
          f"параметров ({100 * trainable / total:.2f}%)")

    criterion = nn.CrossEntropyLoss(
        weight=token_weights(train_data, len(label2id), device),
        ignore_index=-100)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr,
        weight_decay=0.01)
    scheduler = get_scheduler("linear", optimizer=optimizer,
                              num_warmup_steps=0,
                              num_training_steps=len(loader) * args.epochs)

    best_f1, best_state, best_epoch, history = -1.0, None, 0, []
    for ep in range(1, args.epochs + 1):
        loss = run_epoch(model, loader, device, criterion, optimizer, scheduler)
        val_preds = predict_words(model, val_data, device, id2label)
        rep = evaluate(by_split["val"], lambda r: val_preds[r["id"]])
        history.append({"epoch": ep, "loss": round(loss, 4),
                        "val_micro_F1": round(rep["micro"]["F1"], 4)})
        print(f"эпоха {ep}: loss={loss:.4f}, val микро-F1={rep['micro']['F1']:.3f}")
        if rep["micro"]["F1"] >= best_f1:
            best_f1, best_epoch = rep["micro"]["F1"], ep
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    out_dir = Path("models") / f"{args.model}_lora"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state": {n: p.detach().cpu()
                          for n, p in model.named_parameters() if p.requires_grad},
                "id2label": {str(k): v for k, v in id2label.items()},
                "r": 8, "alpha": 16},
               out_dir / "adapter.pt")
    print(f"\nЛучшая эпоха: {best_epoch} (val микро-F1={best_f1:.3f})")

    for split, data in (("val", val_data), ("test", test_data)):
        preds = predict_words(model, data, device, id2label)
        rep = evaluate(by_split[split], lambda r: preds[r["id"]])
        print_report(rep, f"{args.model}+LoRA ({model_name}), {split}: "
                          f"{len(by_split[split])} записей")
        lo, hi = bootstrap_ci(by_split[split], lambda r: preds[r["id"]])
        print(f"95% ДИ микро-F1: [{lo:.3f}, {hi:.3f}]")

    cfg = {"approach": "LoRA (r=8, alpha=16) на query/value + голова классификации",
           "model_name": model_name, "epochs": args.epochs, "batch": args.batch,
           "lr": args.lr, "seed": args.seed,
           "trainable_params": trainable, "total_params": total,
           "best_epoch": best_epoch, "history": history, "device": device}
    Path("configs").mkdir(exist_ok=True)
    Path(f"configs/{args.model}_lora.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nКонфиг сохранён: configs/{args.model}_lora.json")


if __name__ == "__main__":
    main()
