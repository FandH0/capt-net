"""Загрузчики корпусов, манифесты и разбиение по родному языку (L1).

Основной интерфейс — CSV-манифест со столбцами
``utt_id,wav_path,text,speaker,l1,phones``. Он не зависит от конкретной
структуры папок корпуса, поэтому между участниками достаточно передавать
код и манифест (сырые аудио и кеш каждый готовит у себя).

Для удобства есть генератор :func:`iter_librispeech`, который строит
высказывания прямо из стандартной раскладки LibriSpeech.
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field

from .lexicon import sentence_to_phones
from .types import GroundTruth


@dataclass
class Utterance:
    """Одно высказывание корпуса."""

    utt_id: str
    wav_path: str
    text: str
    speaker: str = ""
    l1: str = ""
    phones: list[str] = field(default_factory=list)

    @classmethod
    def from_row(cls, row: dict) -> "Utterance":
        phones = [p for p in str(row.get("phones", "")).split() if p]
        return cls(
            utt_id=row["utt_id"],
            wav_path=row["wav_path"],
            text=row.get("text", ""),
            speaker=row.get("speaker", ""),
            l1=row.get("l1", ""),
            phones=phones,
        )

    def to_row(self) -> dict:
        return {
            "utt_id": self.utt_id,
            "wav_path": self.wav_path,
            "text": self.text,
            "speaker": self.speaker,
            "l1": self.l1,
            "phones": " ".join(self.phones),
        }


MANIFEST_COLUMNS = ["utt_id", "wav_path", "text", "speaker", "l1", "phones"]


def read_manifest(path: str) -> list[Utterance]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [Utterance.from_row(r) for r in rows]


def write_manifest(path: str, utterances: list[Utterance]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for u in utterances:
            writer.writerow(u.to_row())


def annotate_phones(utterances: list[Utterance], cmudict: dict, *, drop_oov: bool = False) -> list[Utterance]:
    """Заполняет поле ``phones`` фонемной цепочкой по CMUdict."""
    for u in utterances:
        u.phones = sentence_to_phones(cmudict, u.text, drop_oov=drop_oov)
    return utterances


def iter_librispeech(root: str, subset: str) -> list[Utterance]:
    """Собирает высказывания из стандартной раскладки LibriSpeech.

    ``root/LibriSpeech/<subset>/<speaker>/<chapter>/<utt>.flac`` и файл
    ``<speaker>-<chapter>.trans.txt`` со строками ``<utt> TRANSCRIPT``.
    """
    base = os.path.join(root, "LibriSpeech", subset)
    if not os.path.isdir(base):
        raise FileNotFoundError(f"каталог не найден: {base}")
    out: list[Utterance] = []
    for speaker in sorted(os.listdir(base)):
        sp = os.path.join(base, speaker)
        if not os.path.isdir(sp):
            continue
        for chapter in sorted(os.listdir(sp)):
            ch = os.path.join(sp, chapter)
            trans_file = os.path.join(ch, f"{speaker}-{chapter}.trans.txt")
            if not os.path.isfile(trans_file):
                continue
            with open(trans_file, encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split(" ", 1)
                    if len(parts) != 2:
                        continue
                    utt_id, text = parts
                    out.append(Utterance(
                        utt_id=utt_id,
                        wav_path=os.path.join(ch, f"{utt_id}.flac"),
                        text=text,
                        speaker=speaker,
                    ))
    return out


def speakers_by_l1(utterances: list[Utterance]) -> dict[str, str]:
    """Отображение ``speaker -> l1`` (последнее значение побеждает)."""
    return {u.speaker: u.l1 for u in utterances if u.speaker}


def l1_folds(speakers: list[str], l1_of: dict[str, str]) -> list[dict]:
    """Кросс-валидация по родному языку (leave-one-L1-group-out).

    L2-ARCTIC содержит 6 групп родных языков по 4 диктора. Возвращает по
    одному фолду на группу: ``{ "test_l1", "train": [...], "test": [...] }``,
    где тестовый фолд — все дикторы одной L1-группы.
    """
    groups: dict[str, list[str]] = {}
    for s in speakers:
        groups.setdefault(l1_of.get(s, "unknown"), []).append(s)

    folds: list[dict] = []
    for held_out in sorted(groups):
        test = sorted(groups[held_out])
        train = sorted(s for g, ss in groups.items() if g != held_out for s in ss)
        folds.append({"test_l1": held_out, "train": train, "test": test})
    return folds


# --------------------------------------------------------------------------- #
# Разметка ошибок (GroundTruth)
# --------------------------------------------------------------------------- #
TRUTH_COLUMNS = ["utt_id", "phones", "is_error", "actual", "l1", "speaker"]


def read_truth_manifest(path: str) -> list[GroundTruth]:
    """Читает разметку ошибок из CSV.

    Столбцы: ``utt_id``, ``phones`` (ожидаемые фонемы через пробел),
    ``is_error`` (``0/1`` через пробел), ``actual`` (фонемы через пробел,
    ``.`` — неизвестно), ``l1``, ``speaker``.
    """
    truths: list[GroundTruth] = []
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            phones = row["phones"].split()
            is_error = [x == "1" for x in row["is_error"].split()]
            actual = [None if x == "." else x for x in row["actual"].split()]
            truths.append(GroundTruth(
                phonemes=phones,
                is_error=is_error,
                actual=actual,
                l1=row.get("l1", "unknown"),
                speaker=row.get("speaker", ""),
                utt_id=row.get("utt_id", ""),
            ))
    return truths


def write_truth_manifest(path: str, truths: list[GroundTruth]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(TRUTH_COLUMNS)
        for t in truths:
            writer.writerow([
                t.utt_id,
                " ".join(t.phonemes),
                " ".join("1" if e else "0" for e in t.is_error),
                " ".join("." if a is None else a for a in t.actual),
                t.l1,
                t.speaker,
            ])


def split_truth_folds(truths: list[GroundTruth]) -> list[dict]:
    """Разбивает разметку ошибок на фолды по L1 (leave-one-L1-group-out).

    Возвращает список фолдов ``{ "test_l1", "train": [GroundTruth],
    "test": [GroundTruth] }`` — по одному фолду на группу родных языков.
    """
    speakers = sorted({t.speaker for t in truths if t.speaker})
    l1_of = {t.speaker: t.l1 for t in truths if t.speaker}
    folds = l1_folds(speakers, l1_of)
    result: list[dict] = []
    for f in folds:
        train_sp = set(f["train"])
        test_sp = set(f["test"])
        result.append({
            "test_l1": f["test_l1"],
            "train": [t for t in truths if t.speaker in train_sp],
            "test": [t for t in truths if t.speaker in test_sp],
        })
    return result


def parse_l2arctic_annotation(line: str) -> tuple[list[str], list[bool], list[str | None]]:
    """Разбирает строку аннотации L2-ARCTIC в ``(phonemes, is_error, actual)``.

    Принятое соглашение (ПРОВЕРЬТЕ на реальном файле корпуса): токены — это
    ARPABET-фонемы (с ударением), а подстановка записана как ``[факт]`` сразу
    после целевой фонемы. Например, ``"D IH1 [IY1] F"`` означает: вместо
    ``IH1`` прозвучало ``IY1``. Ударение снимается, а токен в скобках не
    попадает в ожидаемую цепочку.

    Возвращает ожидаемые фонемы без ударения, флаги ошибок и фактические
    фонемы (``None`` там, где ошибки нет или подстановка неизвестна).
    """
    from .lexicon import strip_stress

    tokens = line.split()
    phonemes: list[str] = []
    is_error: list[bool] = []
    actual: list[str | None] = []

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.startswith("[") and tok.endswith("]"):
            # скобочный токен сам по себе — пропускаем как часть предыдущего
            i += 1
            continue
        phone = strip_stress(tok)
        # следующий токен в скобках — фактическая реализация (подстановка)
        if i + 1 < len(tokens) and tokens[i + 1].startswith("[") and tokens[i + 1].endswith("]"):
            realized = strip_stress(tokens[i + 1][1:-1])
            phonemes.append(phone)
            is_error.append(True)
            actual.append(realized)
            i += 2
        else:
            phonemes.append(phone)
            is_error.append(False)
            actual.append(None)
            i += 1
    return phonemes, is_error, actual
