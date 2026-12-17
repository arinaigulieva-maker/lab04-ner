"""Доп-задание: объединение регулярных выражений и модели с приоритетом полноты.
Плюс замер роста ложных срабатываний (FP) после объединения.
Запуск: python src/evaluate_hybrid.py --model rubert
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

from rules import apply_rules
from metrics import evaluate, bootstrap_ci, print_report

ROOT = Path(__file__).resolve().parent.parent


def model_predict_fn(model_dir, device):
    """pred_fn(record) -> список сущностей модели: [{start, end, label}]."""
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()

    id2label = {int(k): v for k, v in model.config.id2label.items()}
    if any(v.startswith("LABEL_") for v in id2label.values()):
        raise RuntimeError(
            "В config модели нет осмысленных меток (LABEL_0, LABEL_1...). "
            "Нужен список меток из corpus.json."
        )

    def predict(rec):
        text = rec["text"]
        enc = tok(text, return_offsets_mapping=True, truncation=True,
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

    return predict


def hybrid_predict_fn(model_fn):
    """Приоритет полноты: берём всё от модели и добавляем всё от правил."""
    def predict(rec):
        out = list(model_fn(rec))
        seen = {(e["start"], e["end"], e["label"]) for e in out}
        for r in apply_rules(rec["text"]):
            key = (r["start"], r["end"], r["label"])
            if key not in seen:
                out.append({"start": r["start"], "end": r["end"],
                            "label": r["label"]})
                seen.add(key)
        return out

    return predict


def total_fp(rep):
    return sum(m["fp"] for m in rep["per_class"].values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="rubert", choices=["rubert", "scibert"])
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    corpus = json.loads(Path("data/corpus.json").read_text(encoding="utf-8"))
    test = [r for r in corpus["records"] if r["split"] == "test"]
    model_dir = ROOT / "models" / args.model

    model_fn = model_predict_fn(model_dir, device)

    cache = {}

    def cached_model_fn(rec):
        if rec["id"] not in cache:
            cache[rec["id"]] = model_fn(rec)
        return cache[rec["id"]]

    hybrid_fn = hybrid_predict_fn(cached_model_fn)

    rep_model = evaluate(test, cached_model_fn)
    print_report(rep_model, f"Модель {args.model}, test: {len(test)} записей")

    rep_hybrid = evaluate(test, hybrid_fn)
    print_report(rep_hybrid, f"Гибрид (module+rules), test: {len(test)} записей")

    lo, hi = bootstrap_ci(test, hybrid_fn)
    print(f"95% ДИ микро-F1 (гибрид): [{lo:.3f}, {hi:.3f}]")

    fp_m, fp_h = total_fp(rep_model), total_fp(rep_hybrid)
    print(f"\nЛожные срабатывания: модель = {fp_m}, гибрид = {fp_h}, "
          f"рост FP = {fp_h - fp_m}")


if __name__ == "__main__":
    main()
