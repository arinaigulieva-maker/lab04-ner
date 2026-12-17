"""Генератор синтетического корпуса для ЛР №4 (NER-обезличивание).
Запуск: python src/generate_corpus.py
Результат: data/corpus.json + статистика в консоль.
"""
import json
import random
from pathlib import Path

SEED = 42
SCALE = 10        # множитель объёма корпуса: 10 -> ~1450 записей
N_NEGATIVE = 150  # число записей без сущностей

MALE_SURNAMES = [
    "Иванов", "Петров", "Сидоров", "Кузнецов", "Смирнов", "Морозов",
    "Волков", "Зайцев", "Орлов", "Тихонов", "Громов", "Николаев",
    "Петров-Водкин", "Новиков-Прибой", "Мельников-Печерский",
    "Фёдоров", "Михайлов", "Алексеев", "Лебедев", "Семёнов",
    "Егоров", "Павлов", "Козлов", "Степанов", "Никитин", "Соколов",
    "Данилов", "Тарасов", "Киселёв", "Макаров", "Андреев", "Борисов",
]
FEMALE_SURNAMES = [s + "а" for s in MALE_SURNAMES]
MALE_NAMES = ["Иван", "Пётр", "Сергей", "Андрей", "Дмитрий", "Алексей",
              "Николай", "Виктор", "Олег", "Роман", "Артём", "Павел",
              "Максим", "Георгий", "Владимир", "Фёдор", "Григорий", "Юрий",
              "Марк", "Тимофей", "Даниил", "Егор", "Кирилл", "Лев"]
FEMALE_NAMES = ["Анна", "Мария", "Ольга", "Елена", "Ирина", "Наталья",
                "Светлана", "Татьяна", "Юлия", "Ксения", "Вера", "Дарья",
                "Полина", "Алиса", "Ева", "София", "Валерия", "Виктория",
                "Любовь", "Надежда", "Зоя", "Лидия", "Клавдия", "Раиса"]
MALE_PATR = ["Иванович", "Петрович", "Сергеевич", "Андреевич", "Дмитриевич",
             "Алексеевич", "Николаевич", "Викторович", "Олегович", "Романович",
             "Максимович", "Георгиевич", "Владимирович", "Фёдорович",
             "Григорьевич", "Юрьевич", "Тимофеевич", "Данилович"]
FEMALE_PATR = [p[:-1] + "на" for p in MALE_PATR]
ORGS = ["ГБУЗ «Учебная больница №1»", "ГБУЗ «Поликлиника №2»",
        "ГАУЗ «Городская клиническая больница»", "ООО «Медцентр Пример»",
        "ГБУЗ «Республиканская больница»", "Поликлиника №7",
        "ГБУЗ «Примерная поликлиника»", "ООО «Клиника Здоровье»",
        "ГБУЗ «Центральная районная больница»", "ООО «Мед+»",
        "ГАУЗ «Поликлиника №5»", "ООО «Семейный доктор Пример»"]
PLACES = ["г. Петрозаводск", "г. Кондопога", "г. Сортавала", "п. Эссойла",
          "ул. Примерная, д. 1", "ул. Учебная, д. 10", "г. Олонец", "п. Хелюля",
          "г. Сегежа", "г. Костомукша", "п. Шуя", "ул. Лесная, д. 3",
          "ул. Садовая, д. 25", "г. Питкяранта", "п. Пряжа", "г. Медвежьегорск"]
MONTHS = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля",
          "августа", "сентября", "октября", "ноября", "декабря"]

LABELS = ["ИМЯ", "ДАТА", "ТЕЛЕФОН", "ПОЧТА", "ИДЕНТИФИКАТОР",
          "МЕСТО", "ОРГАНИЗАЦИЯ", "ВОЗРАСТ"]

TRANSLIT = str.maketrans({
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya"})


class Patient:
    def __init__(self, idx, rnd):
        self.id = f"pat_{idx:03d}"
        self.gender = rnd.choice(["m", "f"])
        if self.gender == "m":
            self.surname = rnd.choice(MALE_SURNAMES)
            self.name = rnd.choice(MALE_NAMES)
            self.patr = rnd.choice(MALE_PATR)
        else:
            self.surname = rnd.choice(FEMALE_SURNAMES)
            self.name = rnd.choice(FEMALE_NAMES)
            self.patr = rnd.choice(FEMALE_PATR)
        self.age = rnd.randint(18, 89)


def age_str(n):
    if n % 100 in range(11, 15):
        return f"{n} лет"
    if n % 10 == 1:
        return f"{n} год"
    if n % 10 in (2, 3, 4):
        return f"{n} года"
    return f"{n} лет"


def decline_surname(s, gender):
    if "-" in s:
        return "-".join(decline_surname(p, gender) for p in s.split("-"))
    if gender == "m":
        return s + "а"
    return s[:-1] + "ой" if s.endswith("а") else s


def date_str(rnd):
    d, m = rnd.randint(1, 28), rnd.randint(1, 12)
    y = rnd.choice([2025, 2026])
    f = rnd.random()
    if f < 0.40:
        return f"{d:02d}.{m:02d}.{y}"
    if f < 0.70:
        return f"{d} {MONTHS[m - 1]} {y} г."
    if f < 0.85:
        return f"{d:02d}/{m:02d}/{y}"
    return f"{y}-{m:02d}-{d:02d}"


def phone_str(rnd):
    a, b = rnd.randint(900, 999), rnd.randint(0, 999)
    c, d = rnd.randint(0, 99), rnd.randint(0, 99)
    f = rnd.random()
    if f < 0.4:
        return f"+7 {a} {b:03d}-{c:02d}-{d:02d}"
    if f < 0.7:
        return f"8-{a}-{b:03d}-{c:02d}-{d:02d}"
    return f"+7 ({a}) {b:03d}-{c:02d}-{d:02d}"


def email_str(p, rnd):
    return (f"{p.surname.lower().translate(TRANSLIT)}."
            f"{p.name.lower().translate(TRANSLIT)}{rnd.randint(1, 99):02d}@example.org")


def id_str(rnd):
    f = rnd.random()
    if f < 0.4:
        return f"полис {rnd.randint(0, 9999):04d} {rnd.randint(0, 999999):06d}"
    if f < 0.7:
        return (f"СНИЛС {rnd.randint(0, 999):03d}-{rnd.randint(0, 999):03d}-"
                f"{rnd.randint(0, 999):03d} {rnd.randint(0, 99):02d}")
    return ("карта " + " ".join(f"{rnd.randint(0, 9999):04d}" for _ in range(4)))


class Builder:
    def __init__(self):
        self.parts, self.entities = [], []

    def add(self, fragment, label=None):
        start = sum(len(p) for p in self.parts)
        self.parts.append(fragment)
        if label:
            self.entities.append({"start": start, "end": start + len(fragment),
                                  "label": label, "value": fragment})
        return self

    def result(self):
        return "".join(self.parts), self.entities


# --- Шаблоны записей ---

def t_admission(b, p, rnd):
    b.add("Пациент" + ("ка" if p.gender == "f" else "") + ": ")
    if rnd.random() < 0.3:  # инициалы
        b.add(f"{p.surname} {p.name[0]}. {p.patr[0]}.", "ИМЯ")
    else:
        b.add(f"{p.surname} {p.name} {p.patr}", "ИМЯ")
    b.add(", ")
    b.add(age_str(p.age), "ВОЗРАСТ")
    b.add(", ")
    b.add(date_str(rnd), "ДАТА")
    b.add(" поступил в приёмное отделение с жалобами на слабость.")


def t_discharge(b, p, rnd):
    b.add("Выписной эпикриз. ")
    if rnd.random() < 0.3:
        b.add(f"{p.surname} {p.name[0]}. {p.patr[0]}.", "ИМЯ")
    else:
        b.add(f"{p.surname} {p.name} {p.patr}", "ИМЯ")
    b.add(", ")
    b.add(age_str(p.age), "ВОЗРАСТ")
    b.add(", наблюдал" + ("ась" if p.gender == "f" else "") + " в ")
    b.add(rnd.choice(ORGS), "ОРГАНИЗАЦИЯ")
    b.add(" с ")
    b.add(date_str(rnd), "ДАТА")
    b.add(" по ")
    b.add(date_str(rnd), "ДАТА")
    b.add(". Состояние удовлетворительное.")


def t_contacts(b, p, rnd):
    b.add("Телефон для связи: ")
    b.add(phone_str(rnd), "ТЕЛЕФОН")
    b.add(". Электронная почта: ")
    b.add(email_str(p, rnd), "ПОЧТА")
    b.add(".")


def t_registry(b, p, rnd):
    b.add(id_str(rnd), "ИДЕНТИФИКАТОР")
    b.add(" выдан ")
    b.add(rnd.choice(ORGS), "ОРГАНИЗАЦИЯ")
    b.add(". Адрес регистрации: ")
    b.add(rnd.choice(PLACES), "МЕСТО")
    b.add(".")


def t_referral(b, p, rnd):
    b.add("Направление в ")
    b.add(rnd.choice(ORGS), "ОРГАНИЗАЦИЯ")
    b.add(". Врач: ")
    b.add(f"{p.surname} {p.name} {p.patr}", "ИМЯ")
    b.add(". Контактный телефон: ")
    b.add(phone_str(rnd), "ТЕЛЕФОН")
    b.add(".")


def t_address(b, p, rnd):
    b.add("Пациент" + ("ка" if p.gender == "f" else "") + ", ")
    b.add(age_str(p.age), "ВОЗРАСТ")
    b.add(", проживает по адресу: ")
    b.add(rnd.choice(PLACES), "МЕСТО")
    b.add(". Наблюдается в ")
    b.add(rnd.choice(ORGS), "ОРГАНИЗАЦИЯ")
    b.add(".")


def t_declension(b, p, rnd):
    b.add("Данные переданы страховщику для ")
    b.add(f"{decline_surname(p.surname, p.gender)} {p.name[0]}. {p.patr[0]}.", "ИМЯ")
    b.add(" (возраст ")
    b.add(age_str(p.age), "ВОЗРАСТ")
    b.add("). Сверка выполнена ")
    b.add(date_str(rnd), "ДАТА")
    b.add(".")


TEMPLATES = {
    "admission": t_admission, "discharge": t_discharge, "contacts": t_contacts,
    "registry": t_registry, "referral": t_referral, "address": t_address,
    "declension": t_declension,
}
QUOTAS = {"admission": 25, "discharge": 15, "contacts": 25, "registry": 25,
          "referral": 15, "address": 15, "declension": 10}

NEGATIVE = [
    lambda r: f"Доза препарата {r.randint(50, 1000)} мг, приём {r.randint(1, 3)} раза в день.",
    lambda r: f"Температура {r.randint(36, 39)},{r.randint(0, 9)} °C, давление 120/80.",
    lambda r: f"Уровень глюкозы {r.randint(3, 9)},{r.randint(0, 9)} ммоль/л.",
    lambda r: f"Повторный визит через {r.randint(3, 30)} дней.",
    lambda r: f"Анализ сдан в {r.randint(8, 17)}:30.",
    lambda r: f"Протокол №{r.randint(1, 12)}.{r.randint(1, 12):02d} подписан зав. отделением.",
    lambda r: f"Рекомендовано {r.randint(1000, 10000)} шагов в день.",
    lambda r: f"Серия анализов от {r.randint(1, 20)}, {r.randint(21, 27)} и {r.randint(28, 30)} числа.",
    lambda r: f"Код исследования: K{r.randint(10, 99)}.{r.randint(0, 9)}.",
    lambda r: f"История наблюдения № {r.choice([2025, 2026])}-{r.randint(100, 999)}.",
    lambda r: f"Палата {r.randint(1, 30)}, вторая койка.",
    lambda r: f"ЧСС {r.randint(55, 110)} уд/мин, АД 130/85.",
    lambda r: f"Курс лечения {r.randint(5, 21)} дней, контроль через {r.randint(1, 6)} мес.",
    lambda r: f"Вес {r.randint(45, 110)} кг, рост {r.randint(150, 195)} см.",
    lambda r: f"Введено {r.randint(1, 5)} мл раствора внутривенно.",
]


def validate(records):
    errors = []
    for r in records:
        spans = sorted((e["start"], e["end"]) for e in r["entities"])
        for e in r["entities"]:
            if not (0 <= e["start"] < e["end"] <= len(r["text"])):
                errors.append(f"{r['id']}: диапазон вне текста {e}")
            elif r["text"][e["start"]:e["end"]] != e["value"]:
                errors.append(f"{r['id']}: значение не совпадает {e}")
        for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
            if s2 < e1:
                errors.append(f"{r['id']}: пересечение диапазонов {(s1, e1)} и {(s2, e2)}")
    return errors


def main():
    rnd = random.Random(SEED)
    quotas = {t: q * SCALE for t, q in QUOTAS.items()}
    records, pat_idx = [], 0
    while any(q > 0 for q in quotas.values()):
        pat_idx += 1
        p = Patient(pat_idx, rnd)
        available = [t for t, q in quotas.items() if q > 0]
        rnd.shuffle(available)
        for tname in available[:2]:
            quotas[tname] -= 1
            b = Builder()
            TEMPLATES[tname](b, p, rnd)
            text, ents = b.result()
            records.append({"template": tname, "patient": p.id,
                            "text": text, "entities": ents})
    # отрицательные записи — привязываем к пациентам, чтобы не ломать групповое разбиение
    for _ in range(N_NEGATIVE):
        pat_idx += 1
        p = Patient(pat_idx, rnd)
        records.append({"template": "negative", "patient": p.id,
                        "text": rnd.choice(NEGATIVE)(rnd), "entities": []})
    # разбиение по пациентам: 70/15/15
    patients = [f"pat_{i:03d}" for i in range(1, pat_idx + 1)]
    rnd.shuffle(patients)
    n_tr, n_va = int(0.7 * len(patients)), int(0.15 * len(patients))
    split = {}
    for i, pid in enumerate(patients):
        split[pid] = "train" if i < n_tr else "val" if i < n_tr + n_va else "test"
    for i, r in enumerate(records, 1):
        r["id"] = f"rec_{i:04d}"
        r["split"] = split[r["patient"]]
    errors = validate(records)
    if errors:
        raise SystemExit("Ошибки корпуса:\n" + "\n".join(errors))
    counts = {lb: sum(1 for r in records for e in r["entities"] if e["label"] == lb)
              for lb in LABELS}
    split_sizes = {s: sum(1 for r in records if r["split"] == s)
                   for s in ("train", "val", "test")}
    hyphen = sum(1 for r in records for e in r["entities"]
                 if e["label"] == "ИМЯ" and "-" in e["value"])
    initials = sum(1 for r in records for e in r["entities"]
                   if e["label"] == "ИМЯ" and e["value"].count(".") >= 2)
    decl = sum(1 for r in records if r["template"] == "declension")
    out = {"meta": {"seed": SEED, "labels": LABELS, "counts": counts,
                    "split_sizes": split_sizes,
                    "hard_cases": {"инициалы": initials, "дефисы": hyphen,
                                   "склонения": decl}},
           "records": records}
    Path("data").mkdir(exist_ok=True)
    Path("data/corpus.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Записей: {len(records)} ({split_sizes})")
    for lb, c in counts.items():
        print(f"  {lb:14} {c}")
    print(f"Трудные случаи: инициалы={initials}, дефисы={hyphen}, склонения={decl}")
    print("Проверка диапазонов и значений: OK")


if __name__ == "__main__":
    main()
