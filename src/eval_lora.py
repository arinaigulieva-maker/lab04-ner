"""Оценка готового LoRA-адаптера на test, без обучения (~2-3 мин).
Запуск: python src/eval_lora.py
"""
import json
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForTokenClassification

from train_ner import MODELS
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
    for layer in model.bert.encoder.layer:
        for name in ("query", "value"):
            setattr(layer.attention.self, name,
                    LoRALinear(getattr(layer.attention.self, name), r, alpha))


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = MODELS["rubert"][0]

    corpus = json.loads(Path("data/corpus.json").read_text(encoding="utf-8"))
    label2id = {"O": 0}
    for lb in corpus["meta"]["labels"]:
        label2id["B-" + lb] = len(label2id)
        label2id["I-" + lb] = len(label2id)
    id2label = {v: k for k, v in label2id.items()}

    test = [r for r in corpus["records"] if r["split"] == "test"]

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(
        model_name, num_labels=len(label2id),
        id2label=id2label, label2id=label2id).to(device)
    add_lora(model, r=8, alpha=16)

    ad = torch.load(Path("models/rubert_lora/adapter.pt"), map_location="cpu")
    missing, unexpected = model.load_state_dict(ad["state"], strict=False)
    print(f"адаптер: загружено {len(ad['state'])} тензоров; "
          f"не покрыто: {len(missing)}, лишних: {len(unexpected)}")
    model.to(device).eval()

    def predict(rec):
        enc = tok(rec["text"], return_offsets_mapping=True, truncation=True,
                  max_length=128, return_tensors="pt")
        offsets = enc.pop("offset_mapping")[0].tolist()
        with torch.no_grad():
            logits = model(**{k: v.to(device) for k, v in enc.items()}).logits[0]
        ids = logits.argmax(-1).tolist()
        spans, cur = [], None
        for (s, e), idx in zip(offsets, ids):
            if s == e:
                continue
            lab = id2label[idx]
            if lab == "O":
                if cur:
                    spans.append(cur); cur = None
                continue
            if lab.startswith("B-") or cur is None or lab[2:] != cur[2]:
                if cur:
                    spans.append(cur)
                cur = [s, e, lab[2:]]
            else:
                cur[1] = e
        if cur:
            spans.append(cur)
        return [{"start": s, "end": e, "label": l} for s, e, l in spans]

    preds = {r["id"]: predict(r) for r in test}
    pred_fn = lambda r: preds[r["id"]]
    rep = evaluate(test, pred_fn)
    print_report(rep, f"RuBERT+LoRA, test: {len(test)} записей")
    lo, hi = bootstrap_ci(test, pred_fn)
    print(f"95% ДИ микро-F1: [{lo:.3f}, {hi:.3f}]")



if __name__ == "__main__":
    main()
