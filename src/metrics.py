"""Метрики качества распознавания сущностей (строгое совпадение).
Уровень сущностей: совпадают тип, начало и конец.
"""
import random
from collections import defaultdict


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def evaluate(gold_records, pred_fn):
    """pred_fn(record) -> список сущностей [{start, end, label}].
    Возвращает словарь с поклассовыми и агрегированными метриками.
    """
    per_class = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    confusion = defaultdict(int)   # (gold_label, pred_label) -> число пар
    total_chars_ok, total_chars = 0, 0
    for rec in gold_records:
        gold = rec["entities"]
        pred = pred_fn(rec)
        gold_keys = {(e["start"], e["end"], e["label"]) for e in gold}
        pred_keys = {(e["start"], e["end"], e["label"]) for e in pred}
        gold_spans = {(e["start"], e["end"]) for e in gold}
        pred_spans = {(e["start"], e["end"]) for e in pred}
        for e in gold:
            ok = (e["start"], e["end"], e["label"]) in pred_keys
            if ok:
                per_class[e["label"]]["tp"] += 1
            else:
                per_class[e["label"]]["fn"] += 1
                if (e["start"], e["end"]) in pred_spans:  # границы верны, тип нет
                    same_span = [p for p in pred
                                 if (p["start"], p["end"]) == (e["start"], e["end"])]
                    for p in same_span:
                        confusion[(e["label"], p["label"])] += 1
        for e in pred:
            if (e["start"], e["end"], e["label"]) not in gold_keys:
                per_class[e["label"]]["fp"] += 1
        # доля корректно размеченных символов (дополнительная метрика)
        tg, tp_ = _char_tags(rec["text"], gold), _char_tags(rec["text"], pred)
        total_chars_ok += sum(a == b for a, b in zip(tg, tp_))
        total_chars += len(tg)
    report = {}
    tp_sum = fp_sum = fn_sum = 0
    for label, m in per_class.items():
        p, r, f = prf(m["tp"], m["fp"], m["fn"])
        report[label] = {**m, "P": p, "R": r, "F1": f,
                         "misses": m["fn"]}  # пропуски = риск для обезличивания
        tp_sum += m["tp"]; fp_sum += m["fp"]; fn_sum += m["fn"]
    micro_p, micro_r, micro_f = prf(tp_sum, fp_sum, fn_sum)
    macro_f = sum(v["F1"] for v in report.values()) / len(report) if report else 0.0
    return {"per_class": report,
            "micro": {"P": micro_p, "R": micro_r, "F1": micro_f},
            "macro_F1": macro_f,
            "char_accuracy": total_chars_ok / total_chars if total_chars else 1.0,
            "confusion": dict(confusion)}


def _char_tags(text, ents):
    tags = ["O"] * len(text)
    for e in sorted(ents, key=lambda x: x["start"]):
        tags[e["start"]] = "B-" + e["label"]
        for i in range(e["start"] + 1, e["end"]):
            tags[i] = "I-" + e["label"]
    return tags


def bootstrap_ci(gold_records, pred_fn, n=1000, seed=42):
    """Доверительный интервал микро-F1: повторная выборка записей с возвращением."""
    rnd = random.Random(seed)
    f1s = []
    for _ in range(n):
        sample = [gold_records[rnd.randrange(len(gold_records))]
                  for _ in range(len(gold_records))]
        rep = evaluate(sample, pred_fn)
        f1s.append(rep["micro"]["F1"])
    f1s.sort()
    return f1s[int(0.025 * n)], f1s[int(0.975 * n)]


def print_report(rep, title):
    print(f"\n=== {title} ===")
    print(f"{'класс':16} {'TP':>4} {'FP':>4} {'FN':>4} {'P':>6} {'R':>6} {'F1':>6}")
    for label, m in sorted(rep["per_class"].items()):
        print(f"{label:16} {m['tp']:>4} {m['fp']:>4} {m['fn']:>4} "
              f"{m['P']:>6.2f} {m['R']:>6.2f} {m['F1']:>6.2f}")
    print(f"микро: P={rep['micro']['P']:.2f} R={rep['micro']['R']:.2f} "
          f"F1={rep['micro']['F1']:.2f}; макро-F1={rep['macro_F1']:.2f}; "
          f"доля верных символов={rep['char_accuracy']:.4f}")
    if rep["confusion"]:
        print("путаница типов (истина -> предсказание):")
        for (g, p), c in sorted(rep["confusion"].items(), key=lambda x: -x[1]):
            print(f"  {g} -> {p}: {c}")
