"""Прототип веб-тренажёра на Gradio (GOP и CTC).

Запуск::

    uv run python app/app.py --checkpoint checkpoints/ctc100_l3_e8/epoch8.pt \
        --cmudict data/raw/cmudict.dict

Ученик выбирает фразу, записывает её с микрофона (или загружает готовый файл)
и видит фонемы: зелёные — произнесены верно, красные — с ошибкой
(с подсказкой «вместо /X/ прозвучало /Y/»).

Расширения интерфейса:
- эталонная цепочка фонем для выбранной фразы;
- подробная таблица по каждой фонеме (вердикт, числовая оценка, диагноз);
- история попыток в рамках сессии и сравнение с прошлой попыткой той же фразы;
- загрузка готового аудиофайла наряду с записью с микрофона;
- обрезка ведущей/конечной тишины в Gradio перед извлечением признаков;
- очистка истории.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from typing import Any

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

import gradio as gr  # noqa: E402

from capt_net import inference_ctc, lexicon  # noqa: E402
from capt_net.features import wave_to_logmel  # noqa: E402
from capt_net.gop import GopConfig  # noqa: E402
from capt_net.inference import answer_from_logmel, load_checkpoint  # noqa: E402
from capt_net.types import Answer  # noqa: E402

EXAMPLE_PHRASES = [
    "sheep",
    "ship",
    "see",
    "she",
    "beat",
    "bit",
    "peace",
    "peach",
    "full",
    "fool",
    "cat",
    "cut",
    "bad",
    "bed",
    "west",
    "vest",
    "light",
    "right",
    "think",
    "sink",
    "three",
    "tree",
    "Please call Stella.",
    "I think so.",
]

COLOR_MAP = {"верно": "#16a34a", "ошибка": "#dc2626"}

DETAIL_HEADERS_GOP = ["Фонема", "Вердикт", "GOP-score", "Прозвучало", "Подсказка"]
DETAIL_HEADERS_CTC = ["Фонема", "Вердикт", "Оценка", "Прозвучало", "Подсказка"]
HISTORY_HEADERS = ["№", "Время", "Фраза", "Ошибок", "Верно, %", "Краткий итог"]

ABOUT_GOP_MARKDOWN = """
**Как это работает.** Запись приводится к 16 кГц моно, из неё считаются MFCC
с Δ/ΔΔ; нейросеть (MLP или FrameBiLSTM) предсказывает фонемы по кадрам, Витерби
выравнивает их на ожидаемую цепочку, а GOP-score сравнивается с порогом.
Красным отмечены фонемы с ошибкой, для них показано, какая фонема звучала
вероятнее.

**Ограничения.** Это учебный прототип GOP: он не видит вставки лишних звуков,
чувствителен к качеству записи и микрофону; фонемы берутся из CMUdict
(первое произношение слова). Ошибки модели не являются медицинской оценкой.
"""

ABOUT_CTC_MARKDOWN = """
**Как это работает.** Запись приводится к 16 кГц моно, из неё считаются MFCC
с Δ/ΔΔ; BiLSTM предсказывает распределение фонем по кадрам, CTC-loss обучает
распознаватель, жадное декодирование даёт цепочку, а расстояние Левенштейна
сравнивает её с ожидаемой. Результат: замены, пропуски и вставки.

**Ограничения.** Это учебный прототип CTC: ошибка распознавания может стать
ложной тревогой; порог не используется, но качество зависит от микрофона
и домена речи. Фонемы ожидаемой цепочки берутся из CMUdict (первое
произношение слова). Ошибки модели не являются медицинской оценкой.
"""


def describe_phrase(phrase: str, cmudict: dict[str, list[list[str]]]) -> str:
    """Markdown с эталонной цепочкой фонем для выбранной фразы."""
    phrase = (phrase or "").strip()
    if not phrase:
        return "Введите текст фразы — здесь появится эталонная цепочка фонем."
    try:
        phonemes = lexicon.sentence_to_phones(cmudict, phrase)
    except KeyError:
        return "⚠️ Фразу не удалось разобрать: одного из слов нет в CMUdict."
    if not phonemes:
        return "⚠️ В фразе нет слов, известных CMUdict."
    chain = " ".join(f"`/{p}/`" for p in phonemes)
    return f"**Эталонная цепочка ({len(phonemes)} фонем):** {chain}"


def analyze_wave(
    phrase: str,
    audio: Any,
    model,
    cfg,
    cmudict: dict[str, list[list[str]]],
    gop_cfg: GopConfig | None,
    device: str,
    method: str = "gop",
) -> Answer:
    """Полный инференс одной записи; общий код для UI и тестов."""
    phrase = (phrase or "").strip()
    if not phrase:
        raise ValueError("Введите слово или фразу.")
    if audio is None:
        raise ValueError("Запишите фразу с микрофона или загрузите аудиофайл.")
    if isinstance(audio, (tuple, list)) and len(audio) == 2:
        sr, wave = audio
    else:
        wave, sr = audio, cfg.sample_rate
    wave = np.asarray(wave)
    # Gradio 6 c type="numpy" отдаёт int16 в диапазоне -32768..32767;
    # старые версии Gradio и наши тесты — float в диапазоне примерно -1..1.
    if np.issubdtype(wave.dtype, np.integer):
        info = np.iinfo(wave.dtype)
        wave = wave.astype(np.float32) / float(max(abs(info.min), info.max))
    else:
        wave = wave.astype(np.float32)
        if wave.size and float(np.max(np.abs(wave))) > 2.0:
            wave = wave / 32768.0
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    if wave.size == 0:
        raise ValueError("Пустая запись — попробуйте записать фразу ещё раз.")

    try:
        phonemes = lexicon.sentence_to_phones(cmudict, phrase)
    except KeyError as exc:
        msg = str(exc)
        if len(msg) >= 2 and msg[0] == msg[-1] and msg[0] in "'\"":
            msg = msg[1:-1]
        raise ValueError(msg) from exc
    if not phonemes:
        raise ValueError("В фразе нет слов, известных CMUdict.")

    logmel = wave_to_logmel(wave, int(sr), cfg, trim=True)
    if method == "ctc":
        return inference_ctc.answer_from_logmel(model, logmel, phonemes, cfg, device)
    if gop_cfg is None:
        raise ValueError("Для GOP-режима не задан GopConfig.")
    return answer_from_logmel(model, logmel, phonemes, cfg, gop_cfg, device)


def history_rows(history: list[dict]) -> list[list]:
    """Строки для таблицы истории (последние 12 попыток)."""
    return [
        [i + 1, h["time"], h["phrase"], h["errors"], f"{h['accuracy']:.0f}", h["summary"]]
        for i, h in enumerate(history[-12:])
    ]


def build_demo(
    model,
    cfg,
    cmudict: dict[str, list[list[str]]],
    gop_cfg: GopConfig | None,
    device: str,
    checkpoint: str = "",
    method: str = "gop",
) -> gr.Blocks:
    """Собирает Gradio-интерфейс; вынесено отдельно для тестирования."""
    initial_phrase = "sheep"
    checkpoint_name = os.path.basename(os.path.dirname(checkpoint)) or os.path.basename(checkpoint)
    detail_headers = DETAIL_HEADERS_CTC if method == "ctc" else DETAIL_HEADERS_GOP

    def phrase_markdown(phrase: str) -> str:
        return describe_phrase(phrase, cmudict)

    def predict(phrase: str, audio: Any, history: list[dict] | None):
        history = list(history or [])
        try:
            ans = analyze_wave(phrase, audio, model, cfg, cmudict, gop_cfg, device, method)
        except Exception as exc:  # noqa: BLE001 — показываем ошибку в UI
            msg = f"⚠️ {exc}"
            return None, "", msg, [], history_rows(history), history

        phrase = (phrase or "").strip()
        verdicts = ans.verdicts
        n = len(verdicts)
        errors = [v for v in verdicts if v.is_error]
        n_errors = len(errors)
        accuracy = 100.0 * (n - n_errors) / n if n else 0.0

        # сравнение с предыдущей попыткой этой же фразы в текущей сессии
        prev = next((h for h in reversed(history) if h["phrase"] == phrase), None)
        if prev is None:
            comparison = "Это первая попытка для данной фразы."
        else:
            delta = n_errors - prev["errors"]
            if delta < 0:
                comparison = f"👍 Лучше предыдущей попытки на {abs(delta)} ошиб."
            elif delta > 0:
                comparison = f"По сравнению с прошлой попыткой ошибок больше на {delta}."
            else:
                comparison = "Столько же ошибок, как в прошлой попытке этой фразы."

        if n_errors == 0:
            summary = f"### Результат\n**Ошибок не найдено — {n} из {n} фонем верно (100 %).**\n\n{comparison}"
            diagnosis = "**Отлично!** Все ожидаемые фонемы распознаны как верные."
        else:
            summary = (
                f"### Результат\n**Ошибок: {n_errors} из {n} фонем** "
                f"({accuracy:.0f} % фонем верно).\n\n{comparison}"
            )
            lines = [f"- {v.diagnosis or f'фонема /{v.phoneme}/ — ошибка'}" for v in errors]
            if ans.insertions:
                lines.append("- лишние звуки (вставки): " + ", ".join(f"/{p}/" for p in ans.insertions))
            diagnosis = "**Что исправить:**\n" + "\n".join(lines)

        tokens = [
            (f" /{v.phoneme}/ ", "ошибка" if v.is_error else "верно")
            for v in verdicts
        ]
        details = [
            [
                v.phoneme,
                "ошибка" if v.is_error else "верно",
                f"{v.score:.3f}",
                f"/{v.predicted_phone}/" if v.predicted_phone else "—",
                v.diagnosis or "—",
            ]
            for v in verdicts
        ]
        now = datetime.now().strftime("%H:%M:%S")
        history.append({
            "time": now,
            "phrase": phrase,
            "errors": n_errors,
            "total": n,
            "accuracy": accuracy,
            "summary": "; ".join(v.diagnosis for v in errors) or "Без ошибок",
        })
        return tokens, diagnosis, summary, details, history_rows(history), history

    with gr.Blocks(title="Тренажёр английского произношения") as demo:
        gr.Markdown(
            "## Тренажёр английского произношения\n"
            "Выберите слово или фразу, запишите её с микрофона или загрузите "
            "аудиофайл и нажмите «Проверить».\n\n"
            "Зелёные фонемы — верно, красные — ошибка с подсказкой."
        )
        with gr.Row():
            with gr.Column():
                phrase = gr.Dropdown(
                    EXAMPLE_PHRASES,
                    value=initial_phrase,
                    label="Слово или фраза",
                    info="Можно выбрать пример или ввести свою фразу.",
                    allow_custom_value=True,
                )
                reference = gr.Markdown(describe_phrase(initial_phrase, cmudict))
                mic = gr.Audio(
                    sources=["microphone", "upload"],
                    type="numpy",
                    label="Запись с микрофона или аудиофайл",
                )
                with gr.Row():
                    btn = gr.Button("Проверить", variant="primary")
                    clear = gr.Button("Очистить историю")
            with gr.Column():
                summary = gr.Markdown("Результат появится здесь.")
                verdict = gr.HighlightedText(
                    value=[],
                    label="Фонемы",
                    color_map=COLOR_MAP,
                    show_legend=True,
                    show_inline_category=False,
                )
                diagnosis = gr.Markdown("")
        with gr.Accordion("Подробности по фонемам", open=False):
            details = gr.Dataframe(
                headers=detail_headers,
                type="array",
                value=[],
                interactive=False,
                wrap=True,
                max_height=300,
            )
        with gr.Accordion("История попыток в этой сессии", open=True):
            history_table = gr.Dataframe(
                headers=HISTORY_HEADERS,
                type="array",
                value=[],
                interactive=False,
                wrap=True,
                max_height=300,
            )
            gr.Markdown(
                "Хранятся последние 12 записей в рамках текущей сессии: "
                "время, фраза, число ошибок и краткий итог."
            )
        with gr.Accordion("О модели и ограничениях", open=False):
            gr.Markdown(ABOUT_CTC_MARKDOWN if method == "ctc" else ABOUT_GOP_MARKDOWN)
            if method == "ctc":
                gr.Markdown(
                    f"Модель: `{checkpoint_name or 'CTC'}` · режим: `CTC` · устройство: `{device}`."
                )
            else:
                gr.Markdown(
                    f"Модель: `{checkpoint_name or 'GOP'}` · вариант: "
                    f"`{gop_cfg.variant}` · порог: `{gop_cfg.threshold:g}` · устройство: `{device}`."
                )

        history_state = gr.State([])

        btn.click(
            predict,
            inputs=[phrase, mic, history_state],
            outputs=[verdict, diagnosis, summary, details, history_table, history_state],
        )
        phrase.change(phrase_markdown, inputs=[phrase], outputs=[reference])
        demo.load(phrase_markdown, inputs=[phrase], outputs=[reference])
        clear.click(
            lambda history: ([], []),
            inputs=[history_state],
            outputs=[history_table, history_state],
        )

    return demo


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--cmudict", required=True)
    p.add_argument("--variant", default="lpr", choices=["posterior", "lpr", "lpr_freq"])
    p.add_argument("--priors", default="", help="JSON с частотами фонем (для lpr_freq)")
    p.add_argument("--threshold", type=float, default=None,
                   help="порог GOP; пусто — 0.0 для MLP lpr, -3.4297 для FrameBiLSTM lpr, "
                        "0.5 для posterior")
    p.add_argument("--method", default="auto", choices=["auto", "gop", "ctc"],
                   help="тип модели: auto определяет CTC по ключу ctc_phones в чекпойнте")
    p.add_argument("--server-name", default=None, help="адрес сервера Gradio")
    p.add_argument("--server-port", type=int, default=None, help="порт Gradio")
    args = p.parse_args()

    if not os.path.exists(args.checkpoint):
        print(
            f"Файл чекпойнта не найден: {args.checkpoint}\n"
            "Обученная модель: scripts/train_gop.py. Для проверки UI без обучения:\n"
            "  uv run python scripts/make_demo_checkpoint.py --out checkpoints/gop/demo.pt"
        )
        return 1
    if not os.path.exists(args.cmudict):
        print(f"CMUdict не найден: {args.cmudict}\nСкачайте cmudict.dict в data/raw/ (см. docs/data.md).")
        return 1

    device = "cpu"  # тренажёр работает на CPU (план: ответ за 3–5 с)
    cmudict = lexicon.parse_cmudict(args.cmudict)

    probe = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    method = args.method
    if method == "auto":
        method = "ctc" if "ctc_phones" in probe else "gop"

    if method == "ctc":
        model, cfg = inference_ctc.load_checkpoint(args.checkpoint, device)
        gop_cfg = None
    else:
        model, cfg, phones, idx_to_phone = load_checkpoint(args.checkpoint, device)
        if args.threshold is not None:
            threshold = args.threshold
        elif args.variant == "posterior":
            threshold = 0.5
        elif args.variant == "lpr" and getattr(model, "is_sequence_model", False):
            # среднее CV-порогов FrameBiLSTM (gop20_bilstm_r2); для итогового
            # порога на всех 24 дикторах нужен отдельный прогон на L2.
            threshold = -3.4297
        else:
            threshold = 0.0
        priors = None
        if args.priors:
            with open(args.priors, encoding="utf-8") as fh:
                pri = json.load(fh)
            priors = pri.get("priors", pri)
        if args.variant == "lpr_freq" and not priors:
            p.error("для --variant lpr_freq нужен --priors")
        gop_cfg = GopConfig(
            variant=args.variant, threshold=threshold,
            priors=priors if args.variant == "lpr_freq" else None,
        )

    demo = build_demo(model, cfg, cmudict, gop_cfg, device, args.checkpoint, method=method)
    launch_kwargs: dict[str, Any] = {}
    if args.server_name:
        launch_kwargs["server_name"] = args.server_name
    if args.server_port:
        launch_kwargs["server_port"] = args.server_port
    demo.launch(**launch_kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
