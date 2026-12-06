"""Фонемный инвентарь ARPABET и работа со словарём CMUdict.

Фонемы — американский английский (ARPABET), без цифр ударения: ``"AH0"``
приводится к ``"AH"``. Классификатор кадров дополнительно предсказывает
специальный класс тишины :data:`SIL`.
"""
from __future__ import annotations

# 39 фонем ARPABET (без ударения), устойчивый порядок.
PHONEMES: list[str] = [
    "AA", "AE", "AH", "AO", "AW", "AY",
    "EH", "ER", "EY", "IH", "IY",
    "OW", "OY", "UH", "UW",
    "B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N", "NG",
    "P", "R", "S", "SH", "T", "TH", "V", "W", "Y", "Z", "ZH",
]

SIL = "SIL"
"""Специальный класс тишины/не-речи для классификатора кадров."""

ALL_PHONES: list[str] = [SIL] + PHONEMES
"""Все классы кадров: тишина + 39 фонем."""

PHONE_TO_IDX: dict[str, int] = {p: i for i, p in enumerate(ALL_PHONES)}
IDX_TO_PHONE: dict[int, str] = {i: p for i, p in enumerate(ALL_PHONES)}

_VOWELS = set("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())


def is_vowel(phone: str) -> bool:
    """Проверяет, гласная ли фонема (используется, например, при разборе)."""
    return phone in _VOWELS


def strip_stress(phone: str) -> str:
    """``"AH0" -> "AH"`` — убирает цифру ударения ARPABET."""
    return phone.rstrip("012")


def parse_cmudict(path: str) -> dict[str, list[list[str]]]:
    """Читает ``cmudict.dict``.

    Возвращает ``{слово: [ [фонема, ...], ... ]}``. Ключи — в нижнем регистре,
    ударение снято, альтернативные произношения сохранены по порядку.
    """
    result: dict[str, list[list[str]]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(";;;"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            word = parts[0].split("(")[0].lower()
            phones = [strip_stress(p) for p in parts[1:]]
            if not all(p in PHONE_TO_IDX for p in phones):
                continue  # пропускаем фонемы вне нашего инвентаря
            result.setdefault(word, []).append(phones)
    return result


def word_to_phones(cmudict: dict[str, list[list[str]]], word: str) -> list[str]:
    """Фонемы слова по первому произношению CMUdict."""
    key = word.lower().strip()
    if key not in cmudict:
        raise KeyError(f"слово не найдено в CMUdict: {word!r}")
    return list(cmudict[key][0])


def sentence_to_phones(
    cmudict: dict[str, list[list[str]]],
    sentence: str,
    *,
    drop_oov: bool = False,
) -> list[str]:
    """Фонемная цепочка для фразы (пробелы разделяют слова).

    Пунктуация отбрасывается. Если ``drop_oov`` и слово не из словаря —
    слово пропускается; иначе поднимается :class:`KeyError`.
    """
    phones: list[str] = []
    for raw in sentence.split():
        word = "".join(ch for ch in raw if ch.isalpha()).lower()
        if not word:
            continue
        if word not in cmudict:
            if drop_oov:
                continue
            raise KeyError(f"слово не найдено в CMUdict: {raw!r}")
        phones.extend(cmudict[word][0])
    return phones
