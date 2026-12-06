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
