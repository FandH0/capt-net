"""Build docs/presentation_demo.pptx from the current results + docs/presentation.md.

Requires python-pptx (available in the bundled workspace dependency runtime).
"""
from __future__ import annotations

import re
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "presentation_demo.pptx"
CHARTS = ROOT / "results" / "learning_curves" / "plots"

NAVY = RGBColor(0x14, 0x21, 0x3D)
ACCENT = RGBColor(0xFC, 0xA3, 0x11)
TEAL = RGBColor(0x2A, 0x9D, 0x8F)
LIGHT = RGBColor(0xF8, 0xF9, 0xFA)
GRAY = RGBColor(0x5C, 0x67, 0x7D)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DARK = RGBColor(0x20, 0x25, 0x30)


def load_notes(markdown: str) -> dict[int, str]:
    section = markdown.split("## Примерный текст выступления", 1)[1]
    section = section.split("## Ответы на вероятные вопросы", 1)[0]
    parts = re.split(r"\*\*Слайд (\d+)\.\*\*", section)
    notes: dict[int, str] = {}
    for i in range(1, len(parts) - 1, 2):
        notes[int(parts[i])] = re.sub(r"\s+", " ", parts[i + 1]).strip()
    return notes


def set_text(text_frame, text: str, *, size: int, bold: bool = False,
             color: RGBColor = DARK, font: str = "Calibri") -> None:
    text_frame.clear()
    p = text_frame.paragraphs[0]
    p.text = text
    for run in p.runs:
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
        run.font.name = font


def add_title(prs, title: str, subtitle: str | None = None) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(3.05), Inches(1.6), Inches(0.09))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    tb = slide.shapes.add_textbox(Inches(0.8), Inches(1.6), Inches(11.8), Inches(1.3))
    set_text(tb.text_frame, title, size=44, bold=True, color=WHITE)
    if subtitle:
        tb2 = slide.shapes.add_textbox(Inches(0.8), Inches(3.35), Inches(11.8), Inches(1.8))
        tf = tb2.text_frame
        tf.word_wrap = True
        tf.clear()
        p = tf.paragraphs[0]
        p.text = subtitle
        for run in p.runs:
            run.font.size = Pt(22)
            run.font.color.rgb = RGBColor(0xD9, 0xE2, 0xEF)
            run.font.name = "Calibri"


def add_slide(prs, num: int, title: str, bullets: list[str] | None = None,
              table: list[list[str]] | None = None, image: Path | None = None,
              notes: str = "") -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = LIGHT
    bg.line.fill.background()
    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.18), prs.slide_height)
    accent.fill.solid()
    accent.fill.fore_color.rgb = ACCENT
    accent.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.65), Inches(0.35), Inches(12.1), Inches(0.9))
    set_text(tb.text_frame, title, size=29, bold=True, color=NAVY)

    body_top = Inches(1.3)
    if bullets:
        width = Inches(6.2) if image else Inches(12.1)
        box = slide.shapes.add_textbox(Inches(0.75), body_top, width, Inches(5.6))
        tf = box.text_frame
        tf.word_wrap = True
        tf.clear()
        first = True
        for item in bullets:
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            level = 1 if item.startswith("  ") else 0
            p.level = level
            p.text = item.strip()
            p.space_after = Pt(5)
            for run in p.runs:
                run.font.size = Pt(17 if level == 0 else 14)
                run.font.color.rgb = DARK if level == 0 else GRAY
                run.font.name = "Calibri"
        if table:
            top = body_top + Inches(3.9)
        else:
            top = body_top
    else:
        top = body_top

    if table:
        nrows, ncols = len(table), len(table[0])
        if bullets:
            top = body_top + Inches(2.35)
            left = Inches(0.75)
            width = Inches(12.0)
            height = Inches(2.95)
        else:
            left = Inches(0.75)
            width = Inches(12.0)
            height = Inches(5.8)
        shape = slide.shapes.add_table(nrows, ncols, left, top, width, height)
        tbl = shape.table
        for r in range(nrows):
            for c in range(ncols):
                cell = tbl.cell(r, c)
                cell.text = table[r][c]
                for p in cell.text_frame.paragraphs:
                    for run in p.runs:
                        run.font.size = Pt(12)
                        run.font.name = "Calibri"
                        run.font.bold = (r == 0)
                        run.font.color.rgb = WHITE if r == 0 else DARK
                cell.fill.solid()
                cell.fill.fore_color.rgb = NAVY if r == 0 else (RGBColor(0xE8, 0xED, 0xF4) if r % 2 == 0 else WHITE)

    if image and image.exists():
        pic_w = Inches(5.6)
        slide.shapes.add_picture(str(image), Inches(7.05), Inches(1.55), width=pic_w)

    footer = slide.shapes.add_textbox(Inches(11.9), Inches(7.05), Inches(1.0), Inches(0.3))
    tf = footer.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    p.text = str(num)
    for run in p.runs:
        run.font.size = Pt(11)
        run.font.color.rgb = GRAY
    if notes:
        slide.notes_slide.notes_text_frame.text = notes


def main() -> int:
    md = (ROOT / "docs" / "presentation.md").read_text(encoding="utf-8")
    notes = load_notes(md)
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    add_title(
        prs,
        "CAPT-net",
        "Автоматический поиск ошибок произношения фонем: GOP и CTC\n"
        "LibriSpeech + L2-ARCTIC · демоверсия · 19.12.2026",
    )
    prs.slides[-1].notes_slide.notes_text_frame.text = notes.get(1, "")

    add_slide(prs, 2, "Задача: не оценка, а диагноз", [
        "Ошибка произношения: see → she (/S IY/ → /SH IY/)",
        "Нужно вернуть: флаг ошибки, ошибочную фонему и гипотезу о замене",
        "CAPT / MDD: обратная связь для тренировки произношения",
        "Оценка — по событиям детекции, а не только по точности распознавания",
    ], notes=notes.get(2, ""))

    add_slide(prs, 3, "Данные и честный протокол", [
        "Train: LibriSpeech train-clean-100 — 28 539 фраз, 100,45 ч, 251 диктор",
        "GOP и Э6/Э7: сбалансированная подвыборка 20 ч — 5 879 фраз",
        "Dev: LibriSpeech dev-clean — 2 703 фразы, 5,37 ч; выбор эпох, PER/val_acc",
        "Test: L2-ARCTIC annotated — 3 599 фраз, 24 диктора, 6 L1; веса на L2 не учат",
        "CV: leave-one-L1-out, 6 фолдов; «train»-часть фолда — только для порога GOP",
        "Итог: mean ± std F1 по шести test-фолдам",
    ], notes=notes.get(3, ""))

    add_slide(prs, 4, "Способ 1: GOP", [
        "Вход: 13 MFCC + Δ + ΔΔ (39); MLP 256×256, context=2; 126 248 параметров",
        "Flat start → Viterbi → 3 итерации × 3 эпохи",
        "GOP-score → порог; диагноз — другая фонема с максимальным score",
        "+ интерпретируемость, маленькая модель, настраиваемая строгость",
        "− нужны выравнивания; вставки почти не видит (insertion F1 = 0)",
        "− низкий precision и точность диагноза",
    ], notes=notes.get(4, ""))

    add_slide(prs, 5, "Способ 2: CTC", [
        "Вход: 80-мерный log-mel с Δ/ΔΔ → BiLSTM 2×256 (2 205 736 параметров)",
        "CTC-loss → жадное декодирование → Левенштейн",
        "Ошибка = замена / удаление / вставка; диагноз — по несовпавшей фонеме",
        "+ не нужны границы, видит вставки, лучший F1",
        "− ошибка распознавания превращается в ложную тревогу",
    ], notes=notes.get(5, ""))

    add_slide(prs, 6, "Как оцениваем", [
        "Событийные precision, recall, F1; точность диагноза; insertion F1",
        "У CTC дополнительно — dev PER (phone error rate на dev-clean)",
        "CV: mean ± std по 6 фолдам L1; порог GOP — только на train-части",
        "Полная оценка на 3 599 фразах — для Э3 и итогового порога (не независимая)",
        "PER — качество распознавания; F1 — качество детектора ошибок. Это разные вопросы",
        "Третий способ (классификатор ошибок на GOP-признаках) отменён",
    ], notes=notes.get(6, ""))

    add_slide(prs, 7, "Э1: главный результат", [
        "CTC выше GOP во всех 6 фолдах",
        "Лучший F1 — CTC100, 2 слоя, 3 эпохи; GOP — выше recall, но слабый диагноз",
    ], table=[
        ["Способ", "F1 CV", "Precision", "Recall", "Диагноз", "Insertion F1"],
        ["GOP 20 ч, r2, lpr", "0.2560 ± 0.0664", "0.1527", "0.8514", "0.0612", "0"],
        ["CTC 20 ч, 2 слоя", "0.3426 ± 0.0918", "0.2284", "0.7251", "0.4160", "0.0727"],
        ["CTC 100 ч, 2 слоя, e3", "0.3631 ± 0.0938", "0.2531", "0.6782", "0.4385", "0.1051"],
    ], notes=notes.get(7, ""))

    add_slide(prs, 8, "Э4, Э5, Э8: что влияет на GOP", [
        "Э4: posterior / lpr / lpr_freq — F1 0.2563 / 0.2560 / 0.2554; шум",
        "Э5: пер-фонемные пороги — F1 0.2791 ± 0.0747 против 0.2560 ± 0.0664 (+0.023)",
        "Э8: realign 0 / 1 / 2 — F1 0.2598 / 0.2589 / 0.2560",
        "При этом dev val_acc растёт: 0.102 → 0.873 → 0.896",
        "Вывод: больше realign улучшает кадры, но не F1 на L2",
    ], notes=notes.get(8, ""))

    add_slide(prs, 9, "Э6–Э7: архитектура и признаки", [
        "Э7: ctx0 0.2567; ctx1 0.2569; MFCC без Δ 0.2552; log-mel 0.2566; база 0.2560",
        "   Все варианты — в пределах шума; признаки и контекст не дали прироста",
        "Э6: MLP — dev val_acc 0.8962, F1 0.2560 ± 0.0664",
        "Э6: FrameBiLSTM 2×256 — dev val_acc 0.7417 (лучшая 0.7558), F1 0.2880 ± 0.0693",
        "   BiLSTM хуже по кадрам, но лучше по F1 на L2 (+0.032)",
        "CNN не реализовывали по решению команды",
    ], notes=notes.get(9, ""))

    add_slide(prs, 10, "Э9: больше данных, эпох и слоёв CTC", [
        "3 эпохи, 2 слоя: F1 10/20/50/100 ч — 0.3185 / 0.3426 / 0.3549 / 0.3631",
        "   dev PER: 0.4746 / 0.3415 / 0.2642 / 0.2246",
        "8 эпох, 2 слоя: F1 0.3373 / 0.3449 / 0.3525 / 0.3586",
        "   dev PER: 0.3291 / 0.2819 / 0.2301 (e7) / 0.1964",
        "8 эпох, 3 слоя: 20 ч — F1 0.3500 (PER 0.2555); 100 ч — F1 0.3558 (PER 0.1824)",
        "dev PER ↓ везде, но F1 не растёт на 50/100 ч; 3 слоя не лучше 2 на 100 ч",
        "Лучший F1 — 0.3631 (2 слоя, 3 эпохи)",
    ], image=CHARTS / "ctc_val_per.png", notes=notes.get(10, ""))

    add_slide(prs, 11, "Почему PER и F1 расходятся? Э10-пилот", [
        "dev-clean — чистая речь носителей; L2-ARCTIC — акцентированная речь с ошибками",
        "PER — распознавание канонической цепи; F1 — детекция размеченных ошибок",
        "Пилот: 2-слойная CTC100 с epoch3 + 5 эпох на смеси",
        "   100,45 ч LibriSpeech + 19,14 ч неразмеченной L2 (19 340 фраз, 20 не-вьетнамских дикторов) = 119,6 ч",
        "   Тест — только fold5 (вьетнамский L1, 600 фраз); контроль — ctc100_l2_e8",
        "Итог (fold5): F1 0.5584 против 0.5441; precision 0.4527 против 0.4246; recall 0.7284 против 0.7573",
        "   диагноз 0.4997 против 0.4612; insertion F1 0.1366 против 0.0749; dev PER 0.1953 против 0.1964",
        "   Прирост +0.014 F1 — небольшой; один отложенный L1, не доказательство для всех акцентов",
    ], notes=notes.get(11, ""))

    add_slide(prs, 12, "Разбор ошибок Э3", [
        "GOP: худшие фонемы AH (F1 0.002), M (0.026), F (0.051), IY",
        "CTC100: худшие M (0.097), OY (0.127), IY (0.164), AO",
        "Худшие L1 у обоих — korean и arabic; лучший — vietnamese",
        "Матрицы «ожидали → прозвучало» — в results/*_error_analysis.json",
        "Осторожно: состав и объём данных в L1-группах разный",
    ], notes=notes.get(12, ""))

    add_slide(prs, 13, "Ограничения и следующие шаги", [
        "Нет TIMIT; обучение с нуля; L2-ARCTIC — 3 599 аннотированных фраз",
        "Большой разброс по фолдам: std F1 ≈ 0.07–0.09",
        "GOP не видит вставки; порог на 24 дикторах — риск переобучения",
        "CTC пока не в UI и требует калибровки",
        "Э10 — только пилот на одном L1; полный Э10 и CNN не выполнялись",
        "Дальше: полный leave-one-L1-out Э10, CTC в UI, эталонные записи, другие языки",
    ], notes=notes.get(13, ""))

    add_slide(prs, 14, "Демо и итоги", [
        "Демо на CPU: app/app.py + gop20_r2/best.pt, lpr, порог -2.1974876290149794",
        "Живая запись: зелёные/красные фонемы + подсказка «вместо /X/ прозвучало /Y/»",
        "Лучший F1: CTC100 (2 слоя, 3 эпохи) — 0.3631 ± 0.0938",
        "Лучший GOP-вариант по F1: кадровый FrameBiLSTM — 0.2880 ± 0.0693",
        "GOP — интерпретируемый запасной вариант и текущий прототип UI",
        "Спасибо! Вопросы?",
    ], notes=notes.get(14, ""))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print(f"saved {OUT} ({len(prs.slides)} slides)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
