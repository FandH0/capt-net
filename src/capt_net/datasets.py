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
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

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
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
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
TRUTH_COLUMNS = ["utt_id", "phones", "is_error", "actual", "insertions", "l1", "speaker"]


def read_truth_manifest(path: str) -> list[GroundTruth]:
    """Читает разметку ошибок из CSV.

    Столбцы: ``utt_id``, ``phones`` (ожидаемые фонемы через пробел),
    ``is_error`` (``0/1`` через пробел), ``actual`` (фонемы через пробел,
    ``.`` — неизвестно), ``insertions`` (лишние звуки через пробел, ``.`` —
    неизвестно; столбец необязателен), ``l1``, ``speaker``.
    """
    truths: list[GroundTruth] = []
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            phones = row["phones"].split()
            is_error = [x == "1" for x in row["is_error"].split()]
            actual = [None if x == "." else x for x in row["actual"].split()]
            ins_raw = (row.get("insertions") or "").split()
            insertions = [None if x == "." else x for x in ins_raw]
            truths.append(GroundTruth(
                phonemes=phones,
                is_error=is_error,
                actual=actual,
                l1=row.get("l1", "unknown"),
                speaker=row.get("speaker", ""),
                utt_id=row.get("utt_id", ""),
                insertions=insertions,
            ))
    return truths


def write_truth_manifest(path: str, truths: list[GroundTruth]) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(TRUTH_COLUMNS)
        for t in truths:
            writer.writerow([
                t.utt_id,
                " ".join(t.phonemes),
                " ".join("1" if e else "0" for e in t.is_error),
                " ".join("." if a is None else a for a in t.actual),
                " ".join("." if x is None else x for x in t.insertions),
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


def _norm_l2arctic_phone(token: str) -> str | None:
    """Нормализует метку фонемы L2-ARCTIC: убирает ударение, ``*`` и мусор.

    Возвращает ``None`` для тишины (``sil``), неизвестного звука (``err``)
    и пустых меток. Например: ``"AH0" -> "AH"``, ``"AO*" -> "AO"``.

    В реальных TextGrid-файлах L2-ARCTIC встречаются опечатки аннотаторов
    (``ER)``, ``D_``, ``W\\```, ``AH)``, ``V8``) и аллофон ``AX``. Чистим
    токен до букв ARPABET и сводим ``AX`` к ``AH`` из нашего инвентаря.
    """
    t = token.strip().upper()
    if not t or t.lower() in {"sil", "sp", "spn", "err"}:
        return None
    t = re.sub(r"[^A-Z]", "", t)
    if not t or t.lower() in {"sil", "sp", "spn", "err"}:
        return None
    if t == "AX":
        t = "AH"
    return t


@dataclass
class L2ArcticAnnotation:
    """Разметка одного высказывания L2-ARCTIC (тир ``phones``).

    Attributes:
        phonemes: ожидаемые фонемы (без ударения).
        is_error: по позициям — была ли ошибка произношения.
        actual: что прозвучало на позиции замены (``None`` — нет замены/неизвестно).
        insertions: лишние звуки (добавления), ``None`` — звук не опознан.
    """

    phonemes: list[str] = field(default_factory=list)
    is_error: list[bool] = field(default_factory=list)
    actual: list[str | None] = field(default_factory=list)
    insertions: list[str | None] = field(default_factory=list)


def parse_l2arctic_labels(labels: Iterable[str]) -> L2ArcticAnnotation:
    """Разбирает метки тира ``phones`` L2-ARCTIC.

    Формат меток из официальной документации корпуса:

    * обычная фонема (напр. ``AH0``) — произнесено верно;
    * ``CPL,PPL,s`` — замена: ожидалась ``CPL``, прозвучало ``PPL``;
      ``CPL,err,s`` — звук не опознан; ``PPL`` с ``*`` — отклонение от нормы;
    * ``CPL,sil,d`` — пропуск (удаление) фонемы ``CPL``;
    * ``sil,PPL,a`` — вставка (добавление) лишнего звука ``PPL``;
    * ``sil`` / пустые интервалы — тишина, пропускаются.
    """
    ann = L2ArcticAnnotation()
    for raw in labels:
        label = raw.strip()
        if not label:
            continue
        parts = [p.strip() for p in label.split(",")]

        if len(parts) == 1:
            phone = _norm_l2arctic_phone(parts[0])
            if phone is not None:
                ann.phonemes.append(phone)
                ann.is_error.append(False)
                ann.actual.append(None)
            continue

        if len(parts) != 3:
            continue
        cpl, ppl, tag = parts
        tag = tag.lower()

        if tag == "s":                      # замена
            expected = _norm_l2arctic_phone(cpl)
            if expected is None:
                continue
            ann.phonemes.append(expected)
            ann.is_error.append(True)
            ann.actual.append(_norm_l2arctic_phone(ppl))
        elif tag == "d":                    # пропуск
            expected = _norm_l2arctic_phone(cpl)
            if expected is None:
                continue
            ann.phonemes.append(expected)
            ann.is_error.append(True)
            ann.actual.append(None)
        elif tag == "a":                    # вставка
            ann.insertions.append(_norm_l2arctic_phone(ppl))
    return ann


def read_l2arctic_textgrid(path: str, tier_name: str = "phones") -> list[str]:
    """Читает метки указанного тира из TextGrid-аннотации L2-ARCTIC."""
    try:
        from praatio import textgrid
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("для чтения TextGrid нужен praatio — выполните `uv sync`") from exc
    tg = textgrid.openTextgrid(path, includeEmptyIntervals=True)
    try:
        tier = tg.getTier(tier_name)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"в {path} нет тира {tier_name!r}; есть: {tg.tierNames}") from exc
    return [entry.label for entry in tier.entries]


def parse_l2arctic_annotation(path: str, tier_name: str = "phones") -> L2ArcticAnnotation:
    """Парсит TextGrid-аннотацию L2-ARCTIC (файл ``annotation/<utt>.TextGrid``).

    Это основная функция для реальных файлов корпуса: читает тир ``phones``
    и применяет :func:`parse_l2arctic_labels`.
    """
    return parse_l2arctic_labels(read_l2arctic_textgrid(path, tier_name))


# --------------------------------------------------------------------------- #
# Загрузчики корпусов: CMU ARCTIC и L2-ARCTIC
# --------------------------------------------------------------------------- #
L2ARCTIC_L1: dict[str, str] = {
    "ABA": "arabic", "SKA": "arabic", "YBAA": "arabic", "ZHAA": "arabic",
    "BWC": "mandarin", "LXC": "mandarin", "NCC": "mandarin", "TXHC": "mandarin",
    "ASI": "hindi", "RRBI": "hindi", "SVBI": "hindi", "TNI": "hindi",
    "HJK": "korean", "HKK": "korean", "YDCK": "korean", "YKWK": "korean",
    "EBVS": "spanish", "ERMS": "spanish", "MBMPS": "spanish", "NJS": "spanish",
    "HQTV": "vietnamese", "PNV": "vietnamese", "THV": "vietnamese", "TLV": "vietnamese",
}
"""Коды дикторов L2-ARCTIC -> группа родного языка (6 групп по 4 диктора)."""


def cmu_arctic_speaker(dirname: str) -> str:
    """``"cmu_us_bdl_arctic" -> "bdl"`` (если шаблон не подходит — имя как есть)."""
    m = re.search(r"cmu_us_([a-z]+)_arctic", dirname)
    return m.group(1) if m else dirname


def parse_cmu_arctic_data_line(line: str) -> tuple[str, str] | None:
    """Разбирает строку ``txt.done.data``: ``( arctic_a0001 "text" )``.

    Возвращает ``(utt_id, text)`` или ``None`` для пустой/некорректной строки.
    """
    s = line.strip()
    if not s:
        return None
    if s.startswith("("):
        s = s[1:]
    if s.endswith(")"):
        s = s[:-1]
    parts = s.strip().split(maxsplit=1)
    if not parts:
        return None
    utt = parts[0].strip('"')
    text = parts[1].strip().strip('"').replace('"', "") if len(parts) > 1 else ""
    return utt, text


def iter_cmu_arctic(root: str, *, prefixed_ids: bool = True) -> list[Utterance]:
    """Собирает высказывания CMU ARCTIC (``cmu_us_<spk>_arctic``).

    Ожидается стандартная раскладка: ``<speaker>/wav/*.wav`` и
    ``<speaker>/(etc|wav)/txt.done.data``. ``utt_id`` по умолчанию
    ``"<speaker>-<utt>"``, чтобы не было коллизий между дикторами.
    """
    rootp = Path(root)
    out: list[Utterance] = []
    data_files = sorted(rootp.rglob("txt.done.data"))
    if not data_files:
        raise FileNotFoundError(f"в {root} не найдены файлы txt.done.data (CMU ARCTIC)")
    for data_file in data_files:
        parent = data_file.parent
        speaker_dir = parent.parent if parent.name in {"wav", "etc"} else parent
        speaker = cmu_arctic_speaker(speaker_dir.name)
        entries: dict[str, str] = {}
        with open(data_file, encoding="utf-8", errors="replace") as f:
            for line in f:
                parsed = parse_cmu_arctic_data_line(line)
                if parsed:
                    entries[parsed[0]] = parsed[1]
        wav_dir = speaker_dir / "wav"
        if not wav_dir.is_dir():
            wav_dir = data_file.parent
        for utt, text in entries.items():
            wav = wav_dir / f"{utt}.wav"
            if not wav.is_file():
                continue
            utt_id = f"{speaker}-{utt}" if prefixed_ids else utt
            out.append(Utterance(utt_id=utt_id, wav_path=str(wav), text=text, speaker=speaker, l1="en"))
    return out


def iter_l2arctic(root: str, *, annotated_only: bool = False) -> list[Utterance]:
    """Собирает высказывания L2-ARCTIC.

    Ожидается раскладка ``<speaker>/{wav,transcript,annotation}/``.
    ``utt_id`` — ``"<speaker>_<utt>"``; ``l1`` берётся из :data:`L2ARCTIC_L1`.
    """
    rootp = Path(root)
    out: list[Utterance] = []
    for speaker_dir in sorted(p for p in rootp.iterdir() if p.is_dir()):
        wav_dir = speaker_dir / "wav"
        if not wav_dir.is_dir():
            continue
        speaker = speaker_dir.name
        l1 = L2ARCTIC_L1.get(speaker.upper(), "unknown")
        ann_dir = speaker_dir / "annotation"
        for wav in sorted(wav_dir.glob("*.wav")):
            utt = wav.stem
            if annotated_only and not (ann_dir / f"{utt}.TextGrid").is_file():
                continue
            text_file = speaker_dir / "transcript" / f"{utt}.txt"
            text = text_file.read_text(encoding="utf-8").strip() if text_file.is_file() else ""
            out.append(Utterance(
                utt_id=f"{speaker}_{utt}",
                wav_path=str(wav),
                text=text,
                speaker=speaker,
                l1=l1,
            ))
    if not out:
        raise FileNotFoundError(f"в {root} не найдены каталоги <speaker>/wav (L2-ARCTIC)")
    return out


def read_l2arctic_truth(root: str) -> list[GroundTruth]:
    """Собирает разметку ошибок из ``<speaker>/annotation/*.TextGrid`` L2-ARCTIC."""
    rootp = Path(root)
    truths: list[GroundTruth] = []
    for speaker_dir in sorted(p for p in rootp.iterdir() if p.is_dir()):
        ann_dir = speaker_dir / "annotation"
        if not ann_dir.is_dir():
            continue
        speaker = speaker_dir.name
        l1 = L2ARCTIC_L1.get(speaker.upper(), "unknown")
        for tg_path in sorted(ann_dir.iterdir()):
            if tg_path.suffix.lower() != ".textgrid":
                continue
            ann = parse_l2arctic_annotation(str(tg_path))
            if not ann.phonemes:
                continue
            truths.append(GroundTruth(
                phonemes=ann.phonemes,
                is_error=ann.is_error,
                actual=ann.actual,
                insertions=ann.insertions,
                l1=l1,
                speaker=speaker,
                utt_id=f"{speaker}_{tg_path.stem}",
            ))
    return truths
