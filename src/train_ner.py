"""Обучение NER-модели (RuBERT/SciBERT) на синтетическом корпусе.
Запуск: python src/train_ner.py --model rubert --epochs 5 [--seed 42]
"""
import argparse, copy, json, random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_scheduler

from metrics import evaluate, bootstrap_ci, print_report

MAX_LEN = 256
MODELS = {
    "rubert": ("models/base/rubert", "RuBERT-base (DeepPavlov)"),
    "scibert": ("models/base/scibert", "SciBERT (ru scientific)"),
}


def record_spans(r):
    """Сущности записи независимо от названия поля в корпусе."""
    src = None
    for key in ("spans", "entities", "ents", "annotations"):
        if key in r:
            src = r[key]
            break
    if src is None:
        return []
    out = []
    for e in src:
        if not isinstance(e, dict):
            continue
        s, f = e.get("start", e.get("begin")), e.get("end", e.get("finish"))
        lb = e.get("label", e.get("type", e.get("tag")))
        if isinstance(s, list):
            s, f = s[0], s[1]
        if s is None or f is None:
            continue
        out.append({"start": int(s), "end": int(f), "label": lb})
    return out


def token_labels(offsets, spans, label2id):
    """BIO-метка каждого токена по символьным сущностям.

    B- получает токен, чьё начало совпадает с началом сущности;
    остальные токены внутри сущности — I-.
    """
    out = []
    for a, b in offsets:
        lab = "O"
        if a < b:
            for s in spans:
                if s["start"] <= a and b <= s["end"]:
                    lab = ("B-" if a == s["start"] else "I-") + s["label"]
                    break
        out.append(label2id[lab])
    return out


def spans_from_token_labels(text, offsets, tags, id2label):
    """Сборка символьных сущностей из токенных BIO-меток.

    Слияние продолжений (I-) допускает зазор не больше одного пробела;
    новый B- всегда начинает отдельную сущность.
    """
    out, cur = [], None
    for (a, b), t in zip(offsets, tags):
        lab = id2label[t]
        if a >= b:  # спецтокены
            continue
        if lab == "O":
            if cur:
                out.append(cur)
                cur = None
            continue
        new = lab.startswith("B-")
        tag = lab[2:] if lab.startswith(("B-", "I-")) else lab
        if new or cur is None or cur["label"] != tag:
            if cur:
                out.append(cur)
            cur = {"start": int(a), "end": int(b), "label": tag}
        else:
            gap = text[cur["end"]:a]
            if a - cur["end"] <= 1 and gap.strip() == "":
                cur["end"] = max(cur["end"], int(b))
            else:
                out.append(cur)
                cur = {"start": int(a), "end": int(b), "label": tag}
    if cur:
        out.append(cur)
    return out


class NERData(Dataset):
    def __init__(self, records, tok, label2id):
        self.items = []
        for r in records:
            enc = tok(r["text"], truncation=True, max_length=MAX_LEN,
                      return_offsets_mapping=True)
            offsets = enc["offset_mapping"]
            tids = token_labels(offsets, record_spans(r), label2id)
            self.items.append({"rid": r["id"], "ids": enc["input_ids"],
                               "labels": tids, "offsets": offsets,
                               "text": r["text"]})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def collate(batch, pad_id):
    n = max(len(b["ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    labels = torch.full((len(batch), n), -100, dtype=torch.long)
    for i, b in enumerate(batch):
        k = len(b["ids"])
        ids[i, :k] = torch.tensor(b["ids"])
        mask[i, :k] = 1
        labels[i, :k] = torch.tensor(b["labels"])
    return ids, mask, labels


def token_weights(counts):
    """Веса классов, обратные частоте (метка O не завышается)."""
    total = sum(c for k, c in counts.items() if k != "O") or 1
    w = []
    for k, c in counts.items():
        w.append(1.0 if k == "O" else total / max(c, 1))
    s = sum(w)
    return torch.tensor([x * len(w) / s for x in w])


def predict_words(model, data, device, id2label):
    model.eval()
    out = {}
    pad_id = model.bert.config.pad_token_id
    with torch.no_grad():
        for start in range(0, len(data.items), 16):
            chunk = data.items[start:start + 16]
            ids, mask, _ = collate(chunk, pad_id)
            h = model.bert(input_ids=ids.to(device),
                           attention_mask=mask.to(device)).last_hidden_state
            tags = model.emit(model.dropout(h)).argmax(-1).cpu().numpy()
            for i, c in enumerate(chunk):
                n = len(c["offsets"])
                out[c["rid"]] = spans_from_token_labels(
                    c["text"], c["offsets"][:n], tags[i][:n], id2label)
    return out


class NERModel(nn.Module):
    def __init__(self, model_name, num_labels):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.1)
        self.emit = nn.Linear(self.bert.config.hidden_size, num_labels)


def run_epoch(model, loader, device, crit, optimizer, scheduler):
    model.train()
    total, steps = 0.0, 0
    for ids, mask, labels in loader:
        ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
        logits = model.emit(model.dropout(
            model.bert(input_ids=ids, attention_mask=mask).last_hidden_state))
        loss = crit(logits.view(-1, logits.size(-1)), labels.view(-1))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total += loss.item()
        steps += 1
    return total / max(steps, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, default="rubert")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name, model_title = MODELS[args.model]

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

    counts = {lab: 0 for lab in id2label.values()}
    for it in train_data.items:
        for t in it["labels"]:
            counts[id2label[t]] += 1
    crit = nn.CrossEntropyLoss(weight=token_weights(counts).to(device),
                               ignore_index=-100)

    gen = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(train_data, batch_size=args.batch, shuffle=True,
                        collate_fn=lambda b: collate(b, tok.pad_token_id),
                        generator=gen)
    model = NERModel(model_name, len(label2id)).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=0.01)
    scheduler = get_scheduler("linear", optimizer=optimizer,
                              num_warmup_steps=0,
                              num_training_steps=len(loader) * args.epochs)

    best_f1, best_state, best_epoch, history = -1.0, None, 0, []
    for ep in range(1, args.epochs + 1):
        loss = run_epoch(model, loader, device, crit, optimizer, scheduler)
        val_preds = predict_words(model, val_data, device, id2label)
        rep = evaluate(by_split["val"], lambda r: val_preds[r["id"]])
        history.append({"epoch": ep, "loss": round(loss, 4),
                        "val_micro_F1": round(rep["micro"]["F1"], 4)})
        print(f"эпоха {ep}: loss={loss:.4f}, val микро-F1={rep['micro']['F1']:.3f}")
        if rep["micro"]["F1"] >= best_f1:
            best_f1, best_epoch = rep["micro"]["F1"], ep
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    out_dir = Path("models") / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(),
                "id2label": {str(k): v for k, v in id2label.items()}},
               out_dir / "model.pt")
    print(f"\nЛучшая эпоха: {best_epoch} (val микро-F1={best_f1:.3f})")

    for split, data in (("val", val_data), ("test", test_data)):
        preds = predict_words(model, data, device, id2label)
        rep = evaluate(by_split[split], lambda r: preds[r["id"]])
        print_report(rep, f"{args.model} ({model_title}), сид {args.seed}, "
                          f"{split}: {len(by_split[split])} записей")
        lo, hi = bootstrap_ci(by_split[split], lambda r: preds[r["id"]])
        print(f"95% ДИ микро-F1: [{lo:.3f}, {hi:.3f}]")

    Path("configs").mkdir(exist_ok=True)
    cfg = {"approach": "BERT дообучение (baseline)", "model_name": model_name,
           "epochs": args.epochs, "batch": args.batch, "lr": args.lr,
           "seed": args.seed, "max_len": MAX_LEN, "best_epoch": best_epoch,
           "history": history, "device": device}
    Path(f"configs/{args.model}.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Конфиг сохранён: configs/{args.model}.json")


if __name__ == "__main__":
    main()
