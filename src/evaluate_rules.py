"""Оценка базового решения (правила) на тестовой выборке корпуса."""
import json
from pathlib import Path
from metrics import evaluate, bootstrap_ci, print_report
from rules import apply_rules


def main():
    corpus = json.loads(Path("data/corpus.json").read_text(encoding="utf-8"))
    test = [r for r in corpus["records"] if r["split"] == "test"]
    rep = evaluate(test, lambda r: apply_rules(r["text"]))
    print_report(rep, f"Правила (regex), тест: {len(test)} записей")
    lo, hi = bootstrap_ci(test, lambda r: apply_rules(r["text"]))
    print(f"95% ДИ микро-F1 (бутстрэп, seed=42): [{lo:.3f}, {hi:.3f}]")
    misses = {lb: m["misses"] for lb, m in rep["per_class"].items() if m["misses"]}
    print("Пропуски по классам:", misses if misses else "нет")


if __name__ == "__main__":
    main()
