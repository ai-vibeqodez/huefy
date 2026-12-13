import json
import random
from pathlib import Path
from pymorphy3 import MorphAnalyzer

OUT = Path(__file__).parent / "huefy.dataset" / "train.jsonl"
N_PER_TASK = 750
SEED = 42

VOWELS = set("аеёиоуыэюя")
YOT = {"а": "я", "о": "ё", "у": "ю", "э": "е", "ы": "и"}

NOUNS = [
    "пицца", "молоко", "арбуз", "отчёт", "компьютер", "работа", "деньги", "сервер",
    "код", "дедлайн", "кофе", "завтрак", "ужин", "суп", "борщ", "пирог", "сыр",
    "хлеб", "чай", "вода", "стол", "стул", "диван", "кровать", "окно", "дверь",
    "ключ", "телефон", "ноутбук", "монитор", "мышь", "клавиатура", "файл", "папка",
    "проект", "задача", "совещание", "офис", "отпуск", "зарплата", "понедельник",
    "пятница", "дождь", "снег", "ветер", "солнце", "лес", "река", "море", "гора",
    "кот", "собака", "птица", "рыба", "машина", "поезд", "самолёт", "билет", "дорога",
    "книга", "фильм", "музыка", "игра", "новость", "вопрос", "ответ", "пример",
    "модель", "датасет", "скрипт", "ошибка", "память", "карта", "система", "сеть",
    "чайник", "кружка", "тарелка", "ложка", "вилка", "нож", "сковорода", "кастрюля",
    "сумка", "рюкзак", "куртка", "шапка", "ботинок", "носок", "рубашка", "брюки",
    "улица", "дом", "квартира", "подъезд", "лифт", "крыша", "стена", "пол", "потолок"
]

VERBS = [
    "найти", "взять", "убрать", "проверить", "показать", "купить",
    "выбрать", "оставить", "забыть", "принести", "открыть", "починить"
]

ADJ = [
    "вкусный", "горячий", "холодный", "новый", "старый", "большой", "маленький",
    "срочный", "важный", "сложный", "простой", "быстрый", "медленный", "крутой",
    "странный", "тяжёлый", "лёгкий", "свежий", "утренний", "вечерний", "годовой",
    "красный", "синий", "зелёный", "чёрный", "белый", "громкий", "тихий", "чистый"
]

ADV = ["очень", "срочно", "быстро", "вчера", "сегодня", "завтра", "почти", "слишком"]

morph = MorphAnalyzer()

def huefy(word: str) -> str:
    w = word.lower().strip()
    i = 0
    while i < len(w) and w[i] not in VOWELS:
        i += 1
    if i == len(w):
        return "хуе" + w
    rest = w[i:]
    return "ху" + YOT.get(rest[0], rest[0]) + rest[1:]

def parse_first(word):
    parses = morph.parse(word)
    return parses[0] if parses else None

def try_inflect(word, feats):
    try:
        p = parse_first(word)
        f = p.inflect(feats) if p else None
    except Exception:
        f = None
    return f.word if f else None

def make_phrase():
    noun = random.choice(NOUNS)
    p_noun = parse_first(noun)
    gender = p_noun.tag.gender if p_noun else None
    number = (p_noun.tag.number or "sing") if p_noun else "sing"
    animacy = p_noun.tag.animacy if p_noun else None

    def feats_for(case):
        f = {case, number}
        if number == "sing" and gender:
            f.add(gender)
        # pymorphy3: anim/inan передавать только в accs при masc или plur,
        # иначе inflect() вернёт None
        if case == "accs" and (gender == "masc" or number == "plur") and animacy:
            f.add(animacy)
        return f

    case = random.choice(["nomn", "accs"])
    inflected_noun = try_inflect(noun, feats_for(case)) or noun

    adj = random.choice(ADJ)
    inflected_adj = try_inflect(adj, feats_for(case)) or adj

    pattern_type = random.randint(1, 4)
    if pattern_type == 1:
        phrase = f"{inflected_adj} {inflected_noun}"
    elif pattern_type == 2:
        acc_noun = try_inflect(noun, feats_for("accs")) or noun
        phrase = f"{random.choice(VERBS)} {acc_noun}"
        inflected_noun = acc_noun
    elif pattern_type == 3:
        acc_noun = try_inflect(noun, feats_for("accs")) or noun
        acc_adj = try_inflect(adj, feats_for("accs")) or adj
        phrase = f"{random.choice(ADV)} {random.choice(VERBS)} {acc_adj} {acc_noun}"
        inflected_noun = acc_noun
    else:
        phrase = f"{random.choice(ADV)} {inflected_adj} {inflected_noun}"

    return phrase, huefy(inflected_noun)

def main():
    random.seed(SEED)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    samples = []

    all_words = NOUNS + VERBS + ADJ
    for _ in range(N_PER_TASK):
        w = random.choice(all_words)
        if random.random() > 0.4:
            p = parse_first(w)
            forms = [f.word for f in p.lexeme if "Fixd" not in f.tag] if p else []
            if forms:
                w = random.choice(forms)
        samples.append({
            "messages": [
                {"role": "user", "content": w},
                {"role": "assistant", "content": huefy(w)}
            ]
        })

    for _ in range(N_PER_TASK):
        phrase, target = make_phrase()
        samples.append({
            "messages": [
                {"role": "user", "content": phrase},
                {"role": "assistant", "content": target}
            ]
        })

    random.shuffle(samples)
    with OUT.open("w", encoding="utf-8") as f:
        for item in samples:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Сгенерировано {len(samples)} примеров в {OUT}")

if __name__ == "__main__":
    main()