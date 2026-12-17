"""Загрузка контрольных точек через зеркала (каждое — в отдельном процессе).
Запуск: python src/download_models.py
"""
import subprocess
import sys
from pathlib import Path

# (адрес зеркала, подпись для лога) — в порядке приоритета
ENDPOINTS = [
    ("https://hf.aihoster.ru", "AIhoster"),
    ("https://hf-mirror.com", "hf-mirror"),
]

# (локальная папка, [варианты репозитория в порядке приоритета])
TARGETS = [
    ("models/base/rubert", [
        "ai-forever/rubert-base-cased",
        "ai-forever/ruBert-base",
        "DeepPavlov/rubert-base-cased",
    ]),
    ("models/base/scibert", [
        "allenai/scibert_scivocab_uncased",
    ]),
]

# код, который исполняется в отдельном процессе: env задают ДО импорта библиотеки
HELPER = """
import os, sys
os.environ["HF_ENDPOINT"] = sys.argv[1]
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "900"
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id=sys.argv[2],
    local_dir=sys.argv[3],
    allow_patterns=["*.json", "*.txt", "*.model", "pytorch_model.bin"],
    max_workers=2,
)
"""

for folder, repos in TARGETS:
    Path(folder).mkdir(parents=True, exist_ok=True)
    if (Path(folder) / "config.json").exists():
        print(f"=== {folder}: уже скачано, пропускаю")
        continue
    for repo in repos:
        done = False
        for ep, label in ENDPOINTS:
            print(f"=== {repo} -> {folder} (через {label})")
            r = subprocess.run([sys.executable, "-c", HELPER, ep, repo, folder])
            if r.returncode == 0:
                done = True
                break
            print("  не вышло — пробую следующий вариант")
        if done:
            (Path(folder) / "repo_id.txt").write_text(repo, encoding="utf-8")
            break
    else:
        print(f"!! {folder}: ни один вариант не сработал")

print("\nЕсли обе модели скачаны: python src/train_ner.py --model rubert")
