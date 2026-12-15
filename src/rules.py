"""Базовое решение: регулярные выражения для ПОЧТА, ТЕЛЕФОН, ИДЕНТИФИКАТОР."""
import re

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

PHONE_RE = re.compile(
    r"(?:\+7|8)[\s-]?\(?\d{3}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}")

ID_RE = re.compile(
    r"(?:полис\s\d{4}\s\d{6}"
    r"|СНИЛС\s\d{3}-\d{3}-\d{3}\s\d{2}"
    r"|карта\s(?:\d{4}\s){3}\d{4})")


def apply_rules(text):
    """Возвращает список сущностей по правилам."""
    out = []
    for pattern, label in ((EMAIL_RE, "ПОЧТА"), (PHONE_RE, "ТЕЛЕФОН"),
                           (ID_RE, "ИДЕНТИФИКАТОР")):
        for m in pattern.finditer(text):
            out.append({"start": m.start(), "end": m.end(), "label": label,
                        "value": m.group()})
    return out
