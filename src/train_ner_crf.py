"""Доп-задание: CRF-голова поверх BERT (собственная реализация).
Запуск: python src/train_ner_crf.py --model rubert --epochs 5
"""
import argparse, copy, json, random, sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_scheduler

sys.path.insert(0, str(Path(__file__).parent))
from train_ner import (NERData, collate, token_weights, MAX_LEN, MODELS,
                       spans_from_word_labels)
from metrics import evaluate, bootstrap_ci, print_report


class CRF(nn.Module):
    """Линейный CRF: переходы между метками + стартовые переходы.
    Лосс — отрицательный log-likelihood (forward-алгоритм),
    декодирование — Витерби."""

    def __init__(self, num_labels):
        super().__init__()
        self.num_labels = num_labels
        self.trans = nn.Parameter(torch.zeros(num_labels, num_labels))
        self.start = nn.Parameter(torch.zeros(num_labels))

    def _fix(self, emissions, labels):
        # позиции со -100 (спецтокены, паддинг): разрешена только метка O
        valid = labels.ne(-100)
        em = emissions.clone()
        em[~valid] = -1e4
        em[~valid, 0] = 0.0
        tags = labels.masked_fill(~valid, 0)
        return em, tags

    @staticmethod
    def _lse(x, dim):
        m, _ = x.max(dim=dim)
        return m + (x - m.unsqueeze(dim)).exp().sum(dim=dim).log()

    def nll(self, emissions, labels):
        em, tags = self._fix(emissions, labels)
        _, T, _ = em.shape
        alpha = self.start.unsqueeze(0) + em[:, 0]
        for t in range(1, T):
            scores = (alpha.unsqueeze(2) + self.trans.unsqueeze(0)
                      + em[:, t].unsqueeze(1))
            alpha = self._lse(scores, dim=1)
        log_z = self._lse(alpha, dim=1)
        score = self.start[tags[:, 0]] + em[:, 0].gather(1, tags[:, :1]).squeeze(1)
        for t in range(1, T):
            prev, cur = tags[:, t - 1], tags[:, t]
            score = score + self.trans[prev, cur] \
                + em[:, t].gather(1, cur.unsqueeze(1)).squeeze(1)
        return (log_z - score).mean()

    @torch.no_grad()
    def viterbi(self, emissions, valid):
        em = emissions.clone()
        em[~valid] = -1e4
        B, T, L = em.shape
        score = self.start.unsqueeze(0) + em[:, 0]
        bp = torch.zeros(B, T, L, dtype=torch.long, device=em.device)
        for t in range(1, T):
            s = (score.unsqueeze(2) + self.trans.unsqueeze(0)
                 + em[:, t].unsqueeze(1))
            best, idx = s.max(dim=1)
            bp[:, t] = idx
            score = best
        idx = score.argmax(1)
        out = torch.zeros(B, T, dtype=torch.long, device=em.device)
        rows = torch.arange(B, device=em.device)
        for t in range(T - 1, -1, -1):
            out[:, t] = idx
            idx = bp[rows, t, idx]
        return out


class BertCRF(nn.Module):
    def __init__(self, model_name, num_labels):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.1)
        self.emit = nn.Linear(self.bert.config.hidden_size, num_labels)
        self.crf = CRF(num_labels)


def run_epoch(model, loader, device, optimizer, scheduler):
    model.train()
    total, steps = 0.0, 0
    for ids, mask, labels in loader:
        ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
        h = model.bert(input_ids=ids, attention_mask=mask).last_hidden_state
        em = model.emit(model.dropout(h))
        loss = model.crf.nll(em, labels)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total += loss.item()
        steps += 1
    return total / max(steps, 1)


@torch.no_grad()
def predict_words_crf(model, data, device, id2label, batch_size=16):
    model.eval()
    out = {}
    for start in range(0, len(data.items), batch_size):
        chunk = data.items[start:start + batch_size]
        n = max(len(c["ids"]) for c in chunk)
        ids = torch.full((len(chunk), n), model.bert.config.pad_token_id,
                         dtype=torch.long)
        mask = torch.zeros((len(chunk), n), dtype=torch.long)
        for i, c in enumerate(chunk):
            k = len(c["ids"])
            ids[i, :k] = torch.tensor(c["ids"])
            mask[i, :k] = 1
        h = model.bert(input_ids=ids.to(device), attention_mask=mask.to(device))
        em = model.emit(h.last_hidden_state)
        tags = model.crf.viterbi(em, mask.to(device).bool()).cpu().numpy()
        for i, c in enumerate(chunk):
            wl = ["O"] * len(c["spans"])
            seen = set()
            for pos, wid in enumerate(c["word_ids"]):
                if wid is None or wid in seen:
                    continue
                seen.add(wid)
                wl[wid] = id2label[tags[i][pos]]
            out[c["rid"]] = spans_from_word_labels(c["spans"], wl)
    return out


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
    model = BertCRF(model_name, len(label2id)).to(device)

    head_params = [p for n, p in model.named_parameters()
                   if not n.startswith("bert.")]
    optimizer = torch.optim.AdamW(
        [{"params": model.bert.parameters(), "lr": args.lr},
         {"params": head_params, "lr": 1e-3}],
        weight_decay=0.01)
    scheduler = get_scheduler("linear", optimizer=optimizer,
                              num_warmup_steps=0,
                              num_training_steps=len(loader) * args.epochs)

    best_f1, best_state, best_epoch, history = -1.0, None, 0, []
    for ep in range(1, args.epochs + 1):
        loss = run_epoch(model, loader, device, optimizer, scheduler)
        val_preds = predict_words_crf(model, val_data, device, id2label)
        rep = evaluate(by_split["val"], lambda r: val_preds[r["id"]])
        history.append({"epoch": ep, "loss": round(loss, 4),
                        "val_micro_F1": round(rep["micro"]["F1"], 4)})
        print(f"эпоха {ep}: loss={loss:.4f}, val микро-F1={rep['micro']['F1']:.3f}")
        if rep["micro"]["F1"] >= best_f1:
            best_f1, best_epoch = rep["micro"]["F1"], ep
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    out_dir = Path("models") / f"{args.model}_crf"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(),
                "id2label": {str(k): v for k, v in id2label.items()},
                "labels_order": list(id2label.values())},
               out_dir / "model.pt")
    print(f"\nЛучшая эпоха: {best_epoch} (val микро-F1={best_f1:.3f})")

    for split, data in (("val", val_data), ("test", test_data)):
        preds = predict_words_crf(model, data, device, id2label)
        rep = evaluate(by_split[split], lambda r: preds[r["id"]])
        print_report(rep, f"{args.model}+CRF ({model_name}), {split}: "
                          f"{len(by_split[split])} записей")
        lo, hi = bootstrap_ci(by_split[split], lambda r: preds[r["id"]])
        print(f"95% ДИ микро-F1: [{lo:.3f}, {hi:.3f}]")

    cfg = {"approach": "BERT + CRF голова (собственная реализация)",
           "model_name": model_name, "epochs": args.epochs, "batch": args.batch,
           "lr": args.lr, "seed": args.seed, "max_len": MAX_LEN,
           "best_epoch": best_epoch, "history": history, "device": device}
    Path("configs").mkdir(exist_ok=True)
    Path(f"configs/{args.model}_crf.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nКонфиг сохранён: configs/{args.model}_crf.json")


if __name__ == "__main__":
    main()
