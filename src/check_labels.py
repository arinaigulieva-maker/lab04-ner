"""Проверка: как train_ner.py видит сущности корпуса."""
import json, re
from collections import Counter
from pathlib import Path

c = json.loads(Path("data/corpus.json").read_text(encoding="utf-8"))
recs = c["records"]
print("записей:", len(recs))

r = recs[0]
print("ключи записи:", sorted(r.keys()))

found = None
for key in ("spans", "entities", "ents", "annotations"):
    if key in r:
        found = key
        print(f"поле сущностей: {key}")
        print("пример первых 3:", r[key][:3])
        break
if found is None:
    print("!!! поле сущностей не найдено ни под одним из имён:",
          "spans, entities, ents, annotations")


def record_spans(r):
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


for split in ("train", "val", "test"):
    cnt, empty = Counter(), 0
    for r in recs:
        if r.get("split") != split:
            continue
        sp = record_spans(r)
        if not sp:
            empty += 1
        for s in sp:
            cnt[s["label"]] += 1
    print(f"{split}: записей без сущностей: {empty}, метки: {dict(cnt)}")

# пример: первые 40 символов и их сущности у одной train-записи
for r in recs:
    if r.get("split") == "train":
        sp = record_spans(r)
        print("\nпример train-записи:", r["text"][:80])
        for s in sp[:5]:
            frag = r["text"][s["start"]:s["end"]]
            print(f"  {s['label']}: [{s['start']}:{s['end']}] = {frag!r}")
        break
