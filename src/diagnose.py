"""Диагностика: F1 и распределение предсказанных меток на train и val.
Запуск: python src/diagnose.py --model rubert
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from train_ner import MODELS, NERData, predict_words
from metrics import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, default="rubert")
    args = ap.parse_args()
    device = "cpu"
    out_dir = Path("models") / args.model
    model = AutoModelForTokenClassification.from_pretrained(out_dir).to(device)
    tok = AutoTokenizer.from_pretrained(out_dir)
    label2id = model.config.label2id

    corpus = json.loads(Path("data/corpus.json").read_text(encoding="utf-8"))
    by_split = {s: [r for r in corpus["records"] if r["split"] == s]
                for s in ("train", "val")}

    for split in ("train", "val"):
        data = NERData(by_split[split], tok, label2id)
        preds = predict_words(model, data, device, model.config.id2label)
        rep = evaluate(by_split[split], lambda r: preds[r["id"]])
        dist = Counter(e["label"] for r in by_split[split] for e in preds[r["id"]])
        print(f"\n=== {split}: {len(by_split[split])} записей, "
              f"микро-F1={rep['micro']['F1']:.3f}")
        print("предсказанные метки:", dict(dist))
        for r in by_split[split][:2]:
            gold = [(e["label"], r["text"][e["start"]:e["end"]])
                    for e in r["entities"]]
            pred = [(e["label"], r["text"][e["start"]:e["end"]])
                    for e in preds[r["id"]]]
            print(f"\n[{r['id']}] {r['text']}")
            print("  золотые:", gold)
            print("  предсказанные:", pred)


if __name__ == "__main__":
    main()
