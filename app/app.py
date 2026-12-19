"""Прототип веб-тренажёра на Gradio (способ 1, GOP).

Запуск::

    uv run python app/app.py --checkpoint checkpoints/gop/best.pt \
        --cmudict data/raw/cmudict.dict

Ученик выбирает фразу, записывает её с микрофона (или загружает готовый файл)
и видит фонемы: зелёные — произнесены верно, красные — с ошибкой
(с подсказкой «вместо /X/ прозвучало /Y/»).

Расширения интерфейса:
- эталонная цепочка фонем для выбранной фразы;
- подробная таблица по каждой фонеме (вердикт, GOP-score, диагноз);
- история попыток в рамках сессии и сравнение с прошлой попыткой той же фразы;
- загрузка готового аудиофайла наряду с записью с микрофона;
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

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

import gradio as gr  # noqa: E402

from capt_net import lexicon  # noqa: E402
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

DETAIL_HEADERS = ["Фонема", "Вердикт", "GOP-score", "Прозвучало", "Подсказка"]
HISTORY_HEADERS = ["№", "Время", "Фраза", "Ошибок", "Верно, %", "Краткий итог"]

APP_CSS = """
.gradio-container { max-width: 1240px !important; margin: auto !important; }
.hero {
  padding: 22px 26px; border-radius: 20px; margin-bottom: 6px;
  background: linear-gradient(120deg, #0f2744 0%, #155e75 55%, #0f766e 100%);
  color: #fff;
}
.hero h1 { margin: 0 0 6px 0; font-size: 2rem; font-weight: 750; letter-spacing: -0.02em; }
.hero p { margin: 0; opacity: 0.93; font-size: 1.02rem; line-height: 1.45; }
.reference { padding: 10px 14px; border-radius: 12px; background: #f0f9ff; }
.result-summary { padding: 12px 16px; border-radius: 12px; background: #f8fafc; }
.diagnosis { padding: 2px 4px; }
footer { display: none !important; }
"""

HERO_HTML = """
<div class="hero">
  <h1>Тренажёр английского произношения</h1>
  <p>Выберите слово или фразу, произнесите её в микрофон — и увидите, какие фонемы
     прозвучали неверно и что, вероятно, прозвучало вместо них.</p>
</div>
"""

ABOUT_MARKDOWN = """
**Как это работает.** Запись приводится к 16 кГц моно, из неё считаются MFCC
с Δ/ΔΔ; MLP предсказывает фонемы по кадрам, Витерби выравнивает их на ожидаемую
цепочку, а GOP-score сравнивается с порогом. Красным отмечены фонемы с ошибкой,
для них показано, какая фонема звучала вероятнее.

**Ограничения.** Это учебный прототип GOP: он не видит вставки лишних звуков,
чувствителен к качеству записи и микрофону; фонемы берутся из CMUdict
(первое произношение слова). Ошибки модели не являются медицинской оценкой.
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
    gop_cfg: GopConfig,
    device: str,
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
    wave = np.asarray(wave, dtype=np.float32)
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

    logmel = wave_to_logmel(wave, int(sr), cfg)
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
    gop_cfg: GopConfig,
    device: str,
    checkpoint: str = "",
) -> gr.Blocks:
    """Собирает Gradio-интерфейс; вынесено отдельно для тестирования."""
    initial_phrase = "sheep"
    checkpoint_name = os.path.basename(os.path.dirname(checkpoint)) or os.path.basename(checkpoint)

    def phrase_markdown(phrase: str) -> str:
        return describe_phrase(phrase, cmudict)

    def predict(phrase: str, audio: Any, history: list[dict] | None):
        history = list(history or [])
        try:
            ans = analyze_wave(phrase, audio, model, cfg, cmudict, gop_cfg, device)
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
        gr.HTML(HERO_HTML)
        with gr.Row():
            with gr.Column(scale=5):
                phrase = gr.Dropdown(
                    EXAMPLE_PHRASES,
                    value=initial_phrase,
                    label="1. Выберите слово или фразу",
                    info="Можно выбрать пример из списка или ввести свою фразу.",
                    allow_custom_value=True,
                )
                reference = gr.Markdown(
                    describe_phrase(initial_phrase, cmudict),
                    elem_classes=["reference"],
                )
                mic = gr.Audio(
                    sources=["microphone", "upload"],
                    type="numpy",
                    label="2. Запишите фразу с микрофона или загрузите аудиофайл",
                )
                with gr.Row():
                    btn = gr.Button("Проверить", variant="primary")
                    clear = gr.Button("Очистить историю", variant="secondary")
            with gr.Column(scale=6):
                summary = gr.Markdown(
                    "Запишите фразу и нажмите **«Проверить»**.",
                    elem_classes=["result-summary"],
                )
                verdict = gr.HighlightedText(
                    value=[],
                    label="Фонемы: зелёные — верно, красные — ошибка",
                    color_map=COLOR_MAP,
                    show_legend=True,
                    show_inline_category=False,
                )
                diagnosis = gr.Markdown("", elem_classes=["diagnosis"])
        with gr.Accordion("Подробности по фонемам", open=True):
            details = gr.Dataframe(
                headers=DETAIL_HEADERS,
                type="array",
                value=[],
                interactive=False,
                wrap=True,
                max_height=300,
                label=None,
            )
        with gr.Accordion("История попыток в этой сессии", open=True):
            history_table = gr.Dataframe(
                headers=HISTORY_HEADERS,
                type="array",
                value=[],
                interactive=False,
                wrap=True,
                max_height=300,
                label=None,
            )
            gr.Markdown(
                "Хранятся последние 12 записей в рамках текущей сессии; "
                "фраза, число ошибок и краткий итог."
            )
        with gr.Accordion("О модели и ограничениях", open=False):
            gr.Markdown(ABOUT_MARKDOWN)
            gr.Markdown(
                f"Модель: `{checkpoint_name or 'GOP MLP'}` · вариант: "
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
                   help="порог GOP; пусто — 0.0 для lpr, 0.5 для posterior")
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
    model, cfg, phones, idx_to_phone = load_checkpoint(args.checkpoint, device)
    cmudict = lexicon.parse_cmudict(args.cmudict)

    if args.threshold is not None:
        threshold = args.threshold
    else:
        threshold = 0.5 if args.variant == "posterior" else 0.0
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

    demo = build_demo(model, cfg, cmudict, gop_cfg, device, args.checkpoint)
    launch_kwargs: dict[str, Any] = {
        "theme": gr.themes.Soft(primary_hue="teal", secondary_hue="amber"),
        "css": APP_CSS,
    }
    if args.server_name:
        launch_kwargs["server_name"] = args.server_name
    if args.server_port:
        launch_kwargs["server_port"] = args.server_port
    demo.launch(**launch_kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
