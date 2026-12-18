"""Прототип веб-тренажёра на Gradio (способ 1, GOP).

Запуск::

    uv run python app/app.py --checkpoint checkpoints/gop/best.pt \
        --cmudict data/raw/cmudict.dict

Ученик выбирает фразу, записывает её с микрофона и видит фонемы: зелёные —
произнесены верно, красные — с ошибкой (с подсказкой «вместо /X/ прозвучало
/Y/»). Это сценарий ученика из плана.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

import gradio as gr  # noqa: E402

from capt_net import lexicon  # noqa: E402
from capt_net.features import wave_to_logmel  # noqa: E402
from capt_net.gop import GopConfig  # noqa: E402
from capt_net.inference import answer_from_logmel, load_checkpoint  # noqa: E402

EXAMPLE_PHRASES = [
    "sheep",
    "ship",
    "see",
    "she",
    "beat",
    "bit",
    "Please call Stella.",
]

COLOR_MAP = {"верно": "green", "ошибка": "red"}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--cmudict", required=True)
    p.add_argument("--variant", default="lpr", choices=["posterior", "lpr", "lpr_freq"])
    p.add_argument("--priors", default="", help="JSON с частотами фонем (для lpr_freq)")
    p.add_argument("--threshold", type=float, default=None,
                   help="порог GOP; пусто — 0.0 для lpr, 0.5 для posterior")
    args = p.parse_args()

    if not os.path.exists(args.checkpoint):
        print(
            f"Файл чекпоинта не найден: {args.checkpoint}\n"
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
        pri = json.load(open(args.priors, encoding="utf-8"))
        priors = pri.get("priors", pri)
    if args.variant == "lpr_freq" and not priors:
        p.error("для --variant lpr_freq нужен --priors")
    gop_cfg = GopConfig(
        variant=args.variant, threshold=threshold,
        priors=priors if args.variant == "lpr_freq" else None,
    )

    def predict(phrase: str, audio) -> tuple:
        if audio is None:
            return None, "Запишите фразу с микрофона."
        try:
            if isinstance(audio, (tuple, list)) and len(audio) == 2:
                sr, wave = audio
            else:  # некоторые версии Gradio отдают просто массив
                wave, sr = audio, cfg.sample_rate
            wave = np.asarray(wave, dtype=np.float32)

            phonemes = lexicon.sentence_to_phones(cmudict, phrase)
            if not phonemes:
                return None, "Не удалось разобрать фразу: слова не из словаря CMUdict."

            logmel = wave_to_logmel(wave, int(sr), cfg)
            ans = answer_from_logmel(model, logmel, phonemes, cfg, gop_cfg, device)

            tokens = [(" /" + v.phoneme + "/ ", "ошибка" if v.is_error else "верно")
                      for v in ans.verdicts]
            diag = [v.diagnosis for v in ans.verdicts if v.diagnosis]
            text = "\n".join(diag) if diag else "Ошибок не найдено."
            return tokens, text
        except Exception as exc:  # noqa: BLE001
            return None, f"Ошибка: {exc}"

    with gr.Blocks(title="Тренажёр английского произношения") as demo:
        gr.Markdown(
            "## Тренажёр английского произношения\n"
            "Выберите фразу (или введите свою), запишите себя и нажмите «Проверить»."
        )
        phrase = gr.Dropdown(
            EXAMPLE_PHRASES, value="sheep", label="Фраза",
            allow_custom_value=True,
        )
        mic = gr.Audio(sources=["microphone"], type="numpy", label="Запись с микрофона")
        btn = gr.Button("Проверить")
        verdict = gr.HighlightedText(label="Фонемы", color_map=COLOR_MAP)
        diagnosis = gr.Textbox(label="Подсказки", lines=4)
        btn.click(predict, inputs=[phrase, mic], outputs=[verdict, diagnosis])

    demo.launch()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
