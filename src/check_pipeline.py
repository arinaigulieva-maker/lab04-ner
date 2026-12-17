"""Самопроверка конвейера: золото -> метки слов -> восстановление спанов.
Запуск: python src/check_pipeline.py (не мешает идущему обучению).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from train_ner import spans_from_word_labels, words_to_labels


def main():
    corpus = json.loads(Path("data/corpus.json").read_text(encoding="utf-8"))
    bad = 0
    for r in corpus["records"]:
        spans, labels = words_to_labels(r["text"], r["entities"])
        pred = spans_from_word_labels(spans, labels)
        gold = [{"start": e["start"], "end": e["end"], "label": e["label"]}
                for e in r["entities"]]
        if pred != gold:
            bad += 1
            if bad <= 5:
                print(f"\n[{r['id']}] {r['text']}")
                print("  золото:       ", gold)
                print("  восстановлено:", pred)
    n = len(corpus["records"])
    print(f"\nИтого: {n - bad}/{n} записей восстановлены точно")
    if bad:
        print("-> конвейер восстановления расходится с золотом, баг найден")
    else:
        print("-> восстановление точное; подозрение падает на metrics.evaluate")


if __name__ == "__main__":
    main()
