"""Build the visual demo deck (docs/presentation_demo.pptx).

Styled 27-slide deck. Speaker notes are read from docs/presentation.md.
Requires python-pptx (available in the bundled workspace dependency runtime).
"""
from __future__ import annotations

import re
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "presentation_demo.pptx"
CHART_PER = ROOT / "results" / "learning_curves" / "plots" / "ctc_val_per.png"
FORMULA_DIR = ROOT / "docs" / "assets" / "formulas"
VITERBI_IMG = ROOT / "docs" / "assets" / "viterbi_trellis.png"
CTC_LOSS_IMG = ROOT / "docs" / "assets" / "ctc_loss_paths.png"
CTC_GREEDY_IMG = ROOT / "docs" / "assets" / "ctc_greedy_matrix.png"
FONT = "Calibri"


def c(value: str) -> RGBColor:
    return RGBColor.from_string(value)


NAVY = c("0B1F3A")
INK = c("162235")
MUTED = c("5F7087")
TEAL = c("0F766E")
TEAL_BRIGHT = c("14B8A6")
TEAL_PALE = c("E6F5F2")
AMBER = c("D97706")
AMBER_BRIGHT = c("F59E0B")
AMBER_PALE = c("FFF4DE")
BLUE = c("2563EB")
BLUE_PALE = c("EAF2FF")
ROSE = c("BE123C")
ROSE_PALE = c("FFF0F3")
GREEN = c("15803D")
GREEN_PALE = c("EAF7EE")
WHITE = c("FFFFFF")
BG = c("F6F8FB")
BORDER = c("DCE4EE")
CORNER_IN = 0.12  # одинаковый абсолютный радиус у всех основных прямоугольников


# ---------------------------------------------------------------------------
# geometry / typography helpers
# ---------------------------------------------------------------------------
def rect(slide, x, y, w, h, fill, *, line=None, rounded=True, radius=0.10):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(1)
    if rounded:
        try:
            if radius >= 0.45:  # круги/овалы
                shape.adjustments[0] = 0.5
            else:
                shape.adjustments[0] = min(0.5, CORNER_IN / max(min(w, h), 0.01))
        except Exception:
            pass
    shape.shadow.inherit = False
    return shape


def txt(slide, x, y, w, h, text, *, size=16, bold=False, color=INK,
        align=PP_ALIGN.LEFT, font=FONT, anchor=MSO_ANCHOR.TOP, italic=False):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    p.text = text
    for run in p.runs:
        run.font.name = font
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color
    return box


def bullets(slide, x, y, w, h, items, *, size=16, color=INK, spacing=6,
            bullet_color=None):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    for i, item in enumerate(items):
        if isinstance(item, tuple):
            text, level = item
        else:
            text, level = item, 0
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(spacing)
        if level == 0:
            p.text = "•  " + text
            p.level = 0
        else:
            p.text = "     –  " + text
            p.level = 1
        for run in p.runs:
            run.font.name = FONT
            run.font.size = Pt(size if level == 0 else size - 2)
            run.font.color.rgb = bullet_color if (level == 0 and bullet_color and i == 0) else (
                color if level == 0 else MUTED)
    return box


def card(slide, x, y, w, h, *, fill=WHITE, border=BORDER, radius=0.09):
    return rect(slide, x, y, w, h, fill, line=border, rounded=True, radius=radius)


def pill(slide, x, y, w, h, text, *, fill, color=WHITE, size=12, bold=True):
    rect(slide, x, y, w, h, fill, rounded=True, radius=0.4)
    txt(slide, x, y + 0.02, w, h - 0.02, text, size=size, bold=bold,
        color=color, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def load_notes(markdown: str) -> dict[int, str]:
    section = markdown.split("## Примерный текст выступления", 1)[1]
    section = section.split("## Ответы на вероятные вопросы", 1)[0]
    parts = re.split(r"\*\*Слайд (\d+)\.\*\*", section)
    notes = {}
    for i in range(1, len(parts) - 1, 2):
        notes[int(parts[i])] = re.sub(r"\s+", " ", parts[i + 1]).strip()
    return notes


def new_slide(prs, num: int, kicker: str, title: str) -> object:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    rect(slide, 0, 0, 13.333, 7.5, BG, rounded=False)
    # small kicker
    txt(slide, 0.65, 0.26, 11.9, 0.25, kicker.upper(), size=10.5, bold=True, color=TEAL)
    # title
    txt(slide, 0.65, 0.48, 12.1, 0.62, title, size=27, bold=True, color=NAVY)
    # accent underline
    rect(slide, 0.67, 1.12, 0.68, 0.055, TEAL_BRIGHT, rounded=False)
    # footer
    rect(slide, 0.65, 7.03, 12.03, 0.012, BORDER, rounded=False)
    txt(slide, 0.65, 7.11, 8.0, 0.22, "CAPT-net  ·  19.12.2026  ·  защита проекта",
        size=9, color=MUTED)
    txt(slide, 11.4, 7.09, 1.28, 0.26, str(num), size=10.5, bold=True, color=NAVY,
        align=PP_ALIGN.RIGHT)
    return slide


def table(slide, data, x, y, w, h, *, col_widths=None, font_size=11.5,
          header_fill=NAVY, row_fill=WHITE, alt_fill=c("F0F4F9"), first_col_bold=False):
    rows, cols = len(data), len(data[0])
    shp = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shp.table
    if col_widths:
        for i, width in enumerate(col_widths):
            tbl.columns[i].width = Inches(width)
    for r in range(rows):
        for k in range(cols):
            cell = tbl.cell(r, k)
            cell.text = str(data[r][k])
            cell.margin_left = Inches(0.07)
            cell.margin_right = Inches(0.05)
            cell.margin_top = Inches(0.025)
            cell.margin_bottom = Inches(0.025)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = header_fill
            else:
                cell.fill.fore_color.rgb = row_fill if r % 2 else alt_fill
            for p in cell.text_frame.paragraphs:
                for run in p.runs:
                    run.font.name = FONT
                    run.font.size = Pt(font_size)
                    run.font.bold = (r == 0) or (first_col_bold and k == 0)
                    run.font.color.rgb = WHITE if r == 0 else INK
    return tbl


def flow(slide, steps, y=1.55, h=0.95, x=0.68, total_w=11.96, gap=0.28):
    n = len(steps)
    w = (total_w - gap * (n - 1)) / n
    for i, step in enumerate(steps):
        x_i = x + i * (w + gap)
        fill = TEAL_PALE if i % 2 == 0 else BLUE_PALE
        accent = TEAL if i % 2 == 0 else BLUE
        card(slide, x_i, y, w, h, fill=fill, border=None, radius=0.13)
        rect(slide, x_i + 0.12, y + 0.15, 0.045, h - 0.30, accent, rounded=False)
        txt(slide, x_i + 0.24, y + 0.12, w - 0.34, h - 0.18, step, size=11.2,
            bold=True, color=INK, anchor=MSO_ANCHOR.MIDDLE)
        if i < n - 1:
            txt(slide, x_i + w, y + 0.23, gap, 0.5, "→", size=18, bold=True,
                color=MUTED, align=PP_ALIGN.CENTER)


def banner(slide, text, y=6.13, fill=TEAL, size=15):
    card(slide, 0.68, y, 11.96, 0.68, fill=fill, border=None, radius=0.12)
    txt(slide, 0.9, y + 0.05, 11.52, 0.58, text, size=size, bold=True, color=WHITE,
        anchor=MSO_ANCHOR.MIDDLE)


def formula_picture(slide, name, x, y, w, h):
    path = FORMULA_DIR / f"{name}.png"
    with Image.open(path) as image:
        iw, ih = image.size
    scale = min(w / iw, h / ih)
    dw, dh = iw * scale, ih * scale
    slide.shapes.add_picture(
        str(path), Inches(x + (w - dw) / 2), Inches(y + (h - dh) / 2),
        width=Inches(dw), height=Inches(dh),
    )


def stat(slide, x, y, w, h, value, label, *, fill=WHITE, accent=TEAL,
         value_size=25, label_size=11.5):
    card(slide, x, y, w, h, fill=fill)
    rect(slide, x + 0.16, y + 0.18, 0.07, h - 0.36, accent, rounded=False)
    txt(slide, x + 0.36, y + 0.13, w - 0.52, 0.52, value, size=value_size, bold=True,
        color=NAVY)
    txt(slide, x + 0.36, y + 0.66, w - 0.52, h - 0.70, label, size=label_size,
        color=MUTED)


# ---------------------------------------------------------------------------
# slides
# ---------------------------------------------------------------------------
def build(notes: dict[int, str]) -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # 1 — title -------------------------------------------------------------
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    rect(slide, 0, 0, 13.333, 7.5, NAVY, rounded=False)
    # decorative geometry
    rect(slide, 9.9, -1.9, 5.2, 5.2, c("12395A"), rounded=True, radius=0.5)
    rect(slide, 11.25, 4.55, 2.0, 2.0, TEAL, rounded=True, radius=0.5)
    txt(slide, 0.85, 1.02, 9.5, 0.35, "CAPT-NET  ·  ПРОТОТИП ТРЕНАЖЁРА", size=12.5,
        bold=True, color=TEAL_BRIGHT)
    txt(slide, 0.8, 1.55, 10.9, 1.15, "CAPT-net", size=60, bold=True, color=WHITE)
    txt(slide, 0.85, 2.75, 10.8, 0.75, "Автоматический поиск ошибок произношения фонем",
        size=28, color=WHITE)
    txt(slide, 0.85, 3.58, 10.4, 0.55, "GOP и CTC на LibriSpeech + L2-ARCTIC",
        size=19, color=c("A7D8DD"))
    txt(slide, 0.87, 6.55, 11.5, 0.35, "19.12.2026  ·  RTX 3090  ·  Python / PyTorch",
        size=12, color=c("9FB7C9"))
    slide.notes_slide.notes_text_frame.text = notes.get(1, "")

    # 2 — problem statement --------------------------------------------------
    slide = new_slide(prs, 2, "ПРОБЛЕМА", "Обучение произношению с помощью модели")
    txt(slide, 0.68, 1.38, 11.95, 0.78,
        "Учащемуся нужна конкретная обратная связь: какие звуки произнесены неверно "
        "и что получилось вместо них. Оценка «хорошо/плохо» для этого недостаточна.",
        size=17.2, bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
    steps = [
        ("01", "Ученик записывает слово или фразу",
         "Тренируется говорить самостоятельно, когда преподавателя рядом нет.", TEAL),
        ("02", "Модель анализирует запись",
         "Сравнивает произнесённые фонемы с ожидаемой цепочкой из CMUdict.", BLUE),
        ("03", "Ученик получает подсказку",
         "Видит ошибочные фонемы и вероятную замену, затем пробует ещё раз.", AMBER),
    ]
    for i, (number, title, body, accent) in enumerate(steps):
        x = 0.68 + i * 4.03
        card(slide, x, 2.40, 3.83, 2.96, fill=WHITE)
        rect(slide, x + 0.24, 2.66, 0.62, 0.62, TEAL, rounded=True, radius=0.5)
        txt(slide, x + 0.24, 2.76, 0.62, 0.42, number, size=13.5, bold=True, color=WHITE,
            align=PP_ALIGN.CENTER)
        txt(slide, x + 1.02, 2.64, 2.56, 0.78, title, size=15.2, bold=True, color=NAVY,
            anchor=MSO_ANCHOR.MIDDLE)
        txt(slide, x + 0.25, 3.62, 3.34, 1.35, body, size=13.1, color=INK)
    banner(slide, "MDD/CAPT — обнаружение ошибок произношения и объяснение, что именно нужно исправить.",
           y=6.05, fill=NAVY, size=14.5)
    slide.notes_slide.notes_text_frame.text = notes.get(2, "")

    # 3 — answer format ------------------------------------------------------
    slide = new_slide(prs, 3, "ЗАДАЧА", "Форма ответа")
    card(slide, 0.68, 1.52, 5.25, 4.72, fill=WHITE)
    txt(slide, 0.95, 1.75, 4.6, 0.35, "ПРИМЕР ОШИБКИ", size=11, bold=True, color=TEAL)
    # ожидаемые фонемы → прозвучавшие; слова ниже, по центру под своими фонемами
    txt(slide, 0.92, 2.18, 1.9, 0.28, "ОЖИДАЛОСЬ", size=10.2, bold=True, color=TEAL,
        align=PP_ALIGN.CENTER)
    txt(slide, 0.92, 2.50, 1.9, 0.55, "/B AE D/", size=24, bold=True, color=NAVY,
        align=PP_ALIGN.CENTER)
    txt(slide, 0.92, 3.08, 1.9, 0.50, "bad", size=25, bold=True, color=NAVY,
        align=PP_ALIGN.CENTER)
    txt(slide, 2.82, 2.47, 0.55, 0.60, "→", size=30, bold=True, color=MUTED,
        align=PP_ALIGN.CENTER)
    txt(slide, 3.40, 2.18, 2.15, 0.28, "ПРОЗВУЧАЛО", size=10.2, bold=True, color=ROSE,
        align=PP_ALIGN.CENTER)
    txt(slide, 3.40, 2.50, 2.15, 0.55, "/B EH D/", size=24, bold=True, color=NAVY,
        align=PP_ALIGN.CENTER)
    txt(slide, 3.40, 3.08, 2.15, 0.50, "bed", size=25, bold=True, color=NAVY,
        align=PP_ALIGN.CENTER)
    txt(slide, 0.96, 3.98, 4.6, 1.15,
        "Нужно не просто сказать «плохо», а указать,\nкакая фонема ошибочна и что прозвучало вместо неё.",
        size=15.5, color=INK)
    txt(slide, 0.96, 5.62, 4.5, 0.35, "CAPT / MDD  ·  тренировка произношения", size=10.5,
        bold=True, color=MUTED)
    rows = [
        ("01", "Флаг ошибки", "Есть ли ошибка в произношении этой фонемы?"),
        ("02", "Локализация", "Какая именно фонема произнесена неверно?"),
        ("03", "Диагноз", "Что прозвучало вместо неё?"),
    ]
    for i, (number, title, body) in enumerate(rows):
        y = 1.52 + i * 1.59
        card(slide, 6.26, y, 6.36, 1.35, fill=WHITE)
        rect(slide, 6.44, y + 0.28, 0.72, 0.72, TEAL, rounded=True, radius=0.5)
        txt(slide, 6.44, y + 0.40, 0.72, 0.45, number, size=14, bold=True, color=WHITE,
            align=PP_ALIGN.CENTER)
        txt(slide, 7.38, y + 0.20, 4.95, 0.33, title, size=18, bold=True, color=NAVY)
        txt(slide, 7.38, y + 0.62, 4.95, 0.52, body, size=14.2, color=MUTED)
    slide.notes_slide.notes_text_frame.text = notes.get(3, "")

    # 3 — data --------------------------------------------------------------
    slide = new_slide(prs, 4, "ДАННЫЕ", "Данные")
    data_cards = [
        (0.68, "TRAIN", "28 539", "100,45 ч", "251", "loss, accuracy", TEAL),
        (4.58, "DEV", "2 703", "5,37 ч", "40", "val_PER, val_acc", AMBER),
        (8.48, "TEST", "3 599", "3,64 ч", "24",
         "precision, recall, F1,\nточность диагноза, insertion F1", ROSE),
    ]
    for x, tag, n_utts, duration, speakers, metrics, accent in data_cards:
        card(slide, x, 1.52, 3.84, 3.95, fill=WHITE)
        rect(slide, x + 0.24, 1.76, 0.06, 0.38, accent, rounded=False)
        txt(slide, x + 0.44, 1.73, 3.0, 0.35, tag, size=13, bold=True, color=accent)
        txt(slide, x + 0.25, 2.28, 1.35, 0.30, "Фраз", size=10.5, color=MUTED)
        txt(slide, x + 1.55, 2.18, 2.05, 0.45, n_utts, size=21, bold=True, color=NAVY,
            align=PP_ALIGN.RIGHT)
        rect(slide, x + 0.25, 2.76, 3.34, 0.012, BORDER, rounded=False)
        txt(slide, x + 0.25, 2.92, 1.55, 0.30, "Длительность", size=10.5, color=MUTED)
        txt(slide, x + 1.75, 2.83, 1.84, 0.40, duration, size=16, bold=True, color=NAVY,
            align=PP_ALIGN.RIGHT)
        rect(slide, x + 0.25, 3.36, 3.34, 0.012, BORDER, rounded=False)
        txt(slide, x + 0.25, 3.52, 1.35, 0.30, "Дикторов", size=10.5, color=MUTED)
        txt(slide, x + 1.75, 3.43, 1.84, 0.40, speakers, size=16, bold=True, color=NAVY,
            align=PP_ALIGN.RIGHT)
        rect(slide, x + 0.25, 3.96, 3.34, 0.012, BORDER, rounded=False)
        txt(slide, x + 0.25, 4.12, 3.34, 0.28, "Метрики", size=10.5, color=MUTED)
        txt(slide, x + 0.25, 4.44, 3.34, 0.92, metrics, size=12.5, color=INK)
    banner(slide, "CV: leave-one-L1-group-out · 6 фолдов · mean ± std F1 по test-фолдам", y=5.72, fill=TEAL, size=14.5)
    txt(slide, 0.85, 6.56, 11.8, 0.32,
        "В каждом фолде 4 диктора одной L1 — test (599–600 фраз); остальные 20 — train-часть только для порога GOP.",
        size=11.5, color=MUTED, align=PP_ALIGN.CENTER)
    slide.notes_slide.notes_text_frame.text = notes.get(4, "")

    # 5 — features: extraction ------------------------------------------------
    slide = new_slide(prs, 5, "ПРИЗНАКИ", "Признаки: из звука в числа")
    txt(slide, 0.68, 1.36, 11.95, 0.52,
        "Модель не слышит звук напрямую: сначала запись превращается в последовательность числовых векторов — по одному на короткий кадр.",
        size=14.8, color=INK)
    steps = [
        ("01", "Кадры",
         "Речь нарезается на окна по 25 мс с шагом 10 мс. Каждый кадр — короткий спектр сигнала.", TEAL),
        ("02", "log-mel",
         "Из спектра мощности получают 80 полос мел-шкалы и берут логарифм: получается log-mel.", BLUE),
        ("03", "MFCC",
         "Дискретное косинусное преобразование сжимает 80 полос log-mel до 13 коэффициентов.", AMBER),
        ("04", "Δ, ΔΔ, CMVN",
         "Δ и ΔΔ добавляют скорость и ускорение изменения спектра; CMVN нормирует признаки по фразе.", TEAL),
    ]
    for i, (number, title, body, accent) in enumerate(steps):
        x = 0.68 + i * 3.02
        card(slide, x, 2.08, 2.82, 3.55, fill=WHITE)
        txt(slide, x + 0.24, 2.32, 1.9, 0.52, number, size=28, bold=True, color=TEAL)
        txt(slide, x + 0.24, 2.93, 2.35, 0.45, title, size=19, bold=True, color=NAVY)
        txt(slide, x + 0.24, 3.50, 2.35, 1.9, body, size=12.8, color=INK)
    banner(slide, "Итог: для каждого кадра — 39 чисел: 13 MFCC + 13 Δ + 13 ΔΔ.",
           y=6.01, fill=TEAL, size=14)
    slide.notes_slide.notes_text_frame.text = notes.get(5, "")

    # 6 — features: terms and dimensions --------------------------------------
    slide = new_slide(prs, 6, "ПРИЗНАКИ", "Что означают термины: формулы")
    terms = [
        ("01_frame", "Кадр: окно 25 мс, шаг 10 мс",
         "400 отсчётов = 25 мс, 160 = 10 мс при 16 кГц; T — число кадров.", TEAL),
        ("02_mel_logmel", "Мел-шкала и log-mel",
         "H_m — треугольный фильтр; 80 полос, логарифм мощности.", BLUE),
        ("03_mfcc", "MFCC: DCT-II от log-mel",
         "80 полос log-mel сжимаются до 13 коэффициентов.", AMBER),
        ("04_delta", "Δ и ΔΔ: производные по времени",
         "Окно ±2 кадра, веса 1 и 2; на краях берётся ближайший кадр.", TEAL),
        ("05_cmvn", "CMVN: нормировка по высказыванию",
         "Для каждого признака отдельно, по всем кадрам фразы.", BLUE),
        ("06_context", "Контекст: окно соседних кадров",
         "c = 2, D = 39 → 195 чисел; модель видит 5 кадров.", AMBER),
    ]
    for i, (image, term, note, accent) in enumerate(terms):
        col = i % 3
        row = i // 3
        x = 0.68 + col * 4.04
        y = 1.48 + row * 2.66
        card(slide, x, y, 3.84, 2.46, fill=WHITE)
        txt(slide, x + 0.18, y + 0.13, 3.48, 0.36, term, size=12.0, bold=True, color=accent)
        formula_picture(slide, image, x + 0.18, y + 0.55, 3.48, 1.30)
        txt(slide, x + 0.18, y + 1.96, 3.48, 0.40, note, size=10.0, color=MUTED)
    slide.notes_slide.notes_text_frame.text = notes.get(6, "")

    # 7 — GOP: architecture and training --------------------------------------
    slide = new_slide(prs, 7, "СПОСОБ 1", "GOP: архитектура и обучение")
    flow(slide, ["MFCC 39\nна кадр", "MLP 256×256\ncontext = 2", "40 вероятностей\nна кадр"],
         y=1.48, h=1.0, x=0.68, total_w=11.96, gap=0.50)
    card(slide, 0.68, 2.80, 5.90, 3.18, fill=WHITE)
    txt(slide, 0.92, 2.97, 5.35, 0.30, "КАК УСТРОЕНА СЕТЬ", size=11, bold=True, color=TEAL)
    bullets(slide, 0.92, 3.36, 5.35, 2.5, [
        "Вход — 39 признаков; context=2 добавляет два кадра слева и два справа, то есть модель смотрит на пять кадров.",
        "MLP 256×256 содержит 126 248 параметров и предсказывает 40 классов: 39 фонем и тишина.",
        "На выходе — вероятность каждой фонемы для каждого кадра.",
    ], size=12.6, spacing=7)
    card(slide, 6.74, 2.80, 5.90, 3.18, fill=WHITE)
    txt(slide, 6.98, 2.97, 5.35, 0.30, "КАК ОБУЧАЕМ", size=11, bold=True, color=TEAL)
    bullets(slide, 6.98, 3.36, 5.35, 2.5, [
        "Границы фонем во фразе неизвестны: CMUdict даёт только их порядок, а не число кадров на каждую.",
        "Flat start: T кадров делятся между N фонемами почти поровну — это стартовая разметка без обученной модели.",
        "Она нужна, чтобы вообще начать обучение MLP: реальная длительность фонем разная, это лишь начальное приближение.",
        "Дальше Витерби переразмечает кадры по вероятностям MLP; после каждых 3 эпох — снова (realign), всего 3 итерации по 3 эпохи.",
    ], size=11.9, spacing=4)
    banner(slide, "Пример: 100 кадров и 10 фонем → flat start даёт примерно по 10 кадров на фонему; реальные границы уточняет Витерби.",
           y=6.12, fill=TEAL, size=12.8)
    slide.notes_slide.notes_text_frame.text = notes.get(7, "")

    # 8 — Viterbi alignment ---------------------------------------------------
    slide = new_slide(prs, 8, "СПОСОБ 1 · ВИТЕРБИ", "GOP: Витерби по таблице вероятностей")
    txt(slide, 0.68, 1.36, 11.95, 0.42,
        "Строки — ожидаемые фонемы, столбцы — кадры; в клетке — log P(фонема | кадр). Толстая линия — лучший путь, стрелки — stay / next.",
        size=13.4, color=INK)
    slide.shapes.add_picture(str(VITERBI_IMG), Inches(0.68), Inches(1.80), width=Inches(11.96))
    card(slide, 0.68, 5.82, 11.96, 0.92, fill=WHITE)
    formula_picture(slide, "07_viterbi_dp", 0.92, 5.92, 6.30, 0.72)
    txt(slide, 7.42, 5.92, 5.00, 0.72,
        "На каждом шаге: остаться в той же фонеме или перейти к следующей. Максимальную сумму log P восстанавливаем с конца (backtracking).",
        size=11.3, color=INK, anchor=MSO_ANCHOR.MIDDLE)
    slide.notes_slide.notes_text_frame.text = notes.get(8, "")

    # 8 — GOP: score, threshold, diagnosis ------------------------------------
    slide = new_slide(prs, 9, "СПОСОБ 1 · ОЦЕНКА", "GOP: от оценки к диагнозу")
    card(slide, 0.68, 1.50, 5.90, 2.12, fill=WHITE)
    txt(slide, 0.92, 1.68, 5.35, 0.30, "GOP-SCORE: ТРИ ВАРИАНТА", size=11, bold=True, color=TEAL)
    bullets(slide, 0.92, 2.07, 5.35, 1.45, [
        "posterior — средняя вероятность ожидаемой фонемы на её кадрах.",
        "LPR — логарифм отношения правдоподобия ожидаемой фонемы к остальным.",
        "LPR с приором — тот же LPR, но с частотами фонем из train20h.",
    ], size=12.2, spacing=4)
    card(slide, 6.74, 1.50, 5.90, 2.12, fill=WHITE)
    txt(slide, 6.98, 1.68, 5.35, 0.30, "ПОРОГ И ДИАГНОЗ", size=11, bold=True, color=TEAL)
    bullets(slide, 6.98, 2.07, 5.35, 1.45, [
        "Если score ниже порога, фонема считается ошибочной.",
        "Диагноз — другая фонема с максимальным score на тех же кадрах.",
        "Порог может быть общим или своим для каждой фонемы — подробнее на следующем слайде.",
    ], size=12.2, spacing=4)
    card(slide, 0.68, 3.76, 5.90, 1.92, fill=GREEN_PALE, border=None)
    txt(slide, 0.92, 3.92, 5.35, 0.30, "СИЛЬНЫЕ СТОРОНЫ", size=11, bold=True, color=GREEN)
    bullets(slide, 0.92, 4.30, 5.35, 1.2, [
        "Модель маленькая: 126 248 параметров.",
        "Решение объяснимо: видно, какая фонема не прошла порог и какая другая вероятнее.",
    ], size=12.3, spacing=4)
    card(slide, 6.74, 3.76, 5.90, 1.92, fill=ROSE_PALE, border=None)
    txt(slide, 6.98, 3.92, 5.35, 0.30, "ОГРАНИЧЕНИЯ", size=11, bold=True, color=ROSE)
    bullets(slide, 6.98, 4.30, 5.35, 1.2, [
        "Нужно выравнивание Витерби, и его ошибки влияют на оценку.",
        "Вставки не моделируются: insertion F1 = 0; точность диагноза на L2 — 0.0612.",
    ], size=12.3, spacing=4)
    slide.notes_slide.notes_text_frame.text = notes.get(9, "")

    # 9 — GOP thresholds per phoneme ------------------------------------------
    slide = new_slide(prs, 10, "СПОСОБ 1 · Э5", "Пороги по фонемам: общий или свой?")
    txt(slide, 0.68, 1.36, 11.95, 0.50,
        "Порог превращает GOP-score в решение «ошибка / норма»: ошибка, если score ниже порога. Сравниваем один общий порог и свой для каждой фонемы.",
        size=13.8, color=INK)
    card(slide, 0.68, 1.98, 5.90, 3.65, fill=WHITE)
    txt(slide, 0.92, 2.15, 5.35, 0.30, "КАК ПОДБИРАЕМ ПОРОГ (Э5)", size=11, bold=True, color=TEAL)
    bullets(slide, 0.92, 2.55, 5.35, 2.85, [
        "На train-части фолда берём все GOP-score и метки ошибок для каждой фонемы.",
        "Перебираем 200 порогов между min и max score и выбираем тот, что даёт максимальный F1 для этой фонемы.",
        "Свой порог получает фонема с ≥20 наблюдениями, ≥3 ошибками и ≥5 верными; иначе действует общий. В каждом фолде пороги получили все 39 фонем.",
    ], size=12.2, spacing=5)
    card(slide, 6.74, 1.98, 5.90, 3.65, fill=WHITE)
    txt(slide, 6.98, 2.15, 5.35, 0.30, "РЕЗУЛЬТАТ Э5 (6 ФОЛДОВ)", size=11, bold=True, color=TEAL)
    data = [
        ["Порог", "F1 CV", "Precision", "Recall"],
        ["общий", "0.2560 ± 0.0664", "0.1527", "0.8514"],
        ["по фонемам", "0.2791 ± 0.0747", "0.1711", "0.8153"],
    ]
    table(slide, data, 6.98, 2.57, 5.38, 1.35,
          col_widths=[1.45, 1.65, 1.14, 1.14], font_size=10.8, first_col_bold=True)
    bullets(slide, 6.98, 4.12, 5.35, 1.25, [
        "F1 выше на +0.023: precision 0.1527 → 0.1711, но recall 0.8514 → 0.8153.",
        "Меньше ложных тревог — больше пропущенных ошибок. Свой порог подстраивается под распределение score каждой фонемы.",
    ], size=11.6, spacing=4)
    banner(slide, "Вывод: пер-фонемные пороги дают небольшой рост F1, но требуют достаточной статистики и калибровки.",
           y=5.90, fill=TEAL, size=13.6)
    slide.notes_slide.notes_text_frame.text = notes.get(10, "")

    # 9 — CTC: architecture and training --------------------------------------
    slide = new_slide(prs, 11, "СПОСОБ 2", "CTC: архитектура и обучение")
    flow(slide, ["MFCC 39\nна кадр", "BiLSTM 2×256\n2 205 736 параметров",
                 "Распределение\nфонем и blank", "CTC-loss\nбез границ фонем"],
         y=1.48, h=1.0, x=0.68, total_w=11.96, gap=0.28)
    card(slide, 0.68, 2.80, 5.90, 3.18, fill=WHITE)
    txt(slide, 0.92, 2.97, 5.35, 0.30, "BiLSTM: ЧТО ПОДАЁМ И ЧТО ПОЛУЧАЕМ", size=11, bold=True, color=BLUE)
    bullets(slide, 0.92, 3.36, 5.35, 2.5, [
        "BiLSTM читает последовательность кадров в двух направлениях: слева направо и справа налево.",
        "Два слоя по 256 скрытых состояний; общее число параметров — 2 205 736.",
        "На каждом кадре сеть выдаёт вероятности 39 фонем и пустого символа blank.",
    ], size=12.6, spacing=7)
    card(slide, 6.74, 2.80, 5.90, 3.18, fill=WHITE)
    txt(slide, 6.98, 2.97, 5.35, 0.30, "CTC-LOSS: ЧЕМУ УЧИТСЯ СЕТЬ", size=11, bold=True, color=BLUE)
    bullets(slide, 6.98, 3.36, 5.35, 2.5, [
        "CTC-loss суммирует вероятности всех допустимых выравниваний между кадрами и цепочкой фонем.",
        "blank — пустой символ для пауз и повторяющихся соседних фонем.",
        "Готовые границы фонем для обучения не нужны: сеть сама учится сопоставлять кадры и фонемы.",
    ], size=12.6, spacing=7)
    banner(slide, "CTC не требует ручного выравнивания: во время обучения он сам перебирает допустимые соответствия.",
           y=6.12, fill=TEAL, size=13.4)
    slide.notes_slide.notes_text_frame.text = notes.get(11, "")

    # 12 — CTC loss: sum over alignments --------------------------------------
    slide = new_slide(prs, 12, "СПОСОБ 2 · CTC-LOSS", "CTC-loss: сумма всех выравниваний")
    txt(slide, 0.68, 1.36, 11.95, 0.50,
        "Строки — допустимые пути по кадрам: после удаления повторов и blank все они дают BAD. CTC-loss суммирует вероятности всех таких путей.",
        size=13.4, color=INK)
    slide.shapes.add_picture(str(CTC_LOSS_IMG), Inches(1.22), Inches(1.76), width=Inches(10.90))
    banner(slide, "CTC-loss наказывает модель за низкую суммарную вероятность правильного ответа по всем допустимым выравниваниям.",
           y=5.72, fill=TEAL, size=13.0)
    slide.notes_slide.notes_text_frame.text = notes.get(12, "")

    # 13 — CTC greedy decoding: probability matrix ----------------------------
    slide = new_slide(prs, 13, "СПОСОБ 2 · ЖАДНОЕ ДЕКОДИРОВАНИЕ", "CTC: от вероятностей по кадрам к фонемам")
    txt(slide, 0.68, 1.36, 11.95, 0.50,
        "Каждый столбец — кадр; в клетках — вероятности классов. Жадный декодер берёт максимум в столбце, затем убирает повторы и blank.",
        size=13.4, color=INK)
    slide.shapes.add_picture(str(CTC_GREEDY_IMG), Inches(1.22), Inches(1.76), width=Inches(10.90))
    banner(slide, "Жадное декодирование: argmax по кадрам → убрать повторы и blank → распознанная цепочка BAD.",
           y=5.72, fill=TEAL, size=13.0)
    slide.notes_slide.notes_text_frame.text = notes.get(13, "")

    # 10 — CTC: decoding and diagnosis ----------------------------------------
    slide = new_slide(prs, 14, "СПОСОБ 2 · ДЕКОДИРОВАНИЕ", "CTC: как получить фонемы и ошибки")
    flow(slide, ["Вероятности\nна кадрах", "Жадное\nдекодирование", "Распознанная\nцепочка",
                 "Левенштейн\nс ожидаемой", "Диагноз\nи вставки"],
         y=1.48, h=1.0, x=0.68, total_w=11.96, gap=0.28)
    card(slide, 0.68, 2.80, 5.90, 2.48, fill=WHITE)
    txt(slide, 0.92, 2.97, 5.35, 0.30, "ОТ ВЕРОЯТНОСТЕЙ К ЦЕПОЧКЕ", size=11, bold=True, color=TEAL)
    bullets(slide, 0.92, 3.36, 5.35, 1.75, [
        "Жадное декодирование выбирает самую вероятную фонему на каждом кадре.",
        "Повторы и blank убираются; остаётся распознанная цепочка фонем.",
    ], size=12.6, spacing=7)
    card(slide, 6.74, 2.80, 5.90, 2.48, fill=WHITE)
    txt(slide, 6.98, 2.97, 5.35, 0.30, "ОТЛИЧИЯ ОТ ОЖИДАНИЯ", size=11, bold=True, color=TEAL)
    bullets(slide, 6.98, 3.36, 5.35, 1.75, [
        "Левенштейн выравнивает распознанную и ожидаемую цепочки с минимальным числом правок.",
        "Замены и пропуски становятся ошибочными фонемами; лишние звуки перечисляются как вставки.",
        "Для замены диагноз — фонема, которая прозвучала на месте ожидаемой.",
    ], size=12.1, spacing=4)
    banner(slide, "Сильные стороны CTC: выше F1 и видны вставки. Ограничение: ошибка распознавания может стать ложной тревогой.",
           y=5.70, fill=NAVY, size=13.3)
    slide.notes_slide.notes_text_frame.text = notes.get(14, "")

    # 6 — evaluation --------------------------------------------------------
    slide = new_slide(prs, 15, "ОЦЕНКА", "Как оцениваем")
    metrics = [
        ("F1", "Precision и recall по событиям: ошибочно произнесённая фонема.", TEAL, TEAL_PALE),
        ("Диагноз", "Доля ошибок, для которых верно названа прозвучавшая фонема.", BLUE, BLUE_PALE),
        ("Insertion F1", "Оценка лишних звуков вне ожидаемой цепочки: CTC их находит, GOP — нет.", AMBER, AMBER_PALE),
        ("dev PER", "Phone error rate на dev-clean: доля ошибок распознавания; используется у CTC.", ROSE, ROSE_PALE),
    ]
    for i, (value, label, accent, pale) in enumerate(metrics):
        x = 0.68 + i * 3.03
        card(slide, x, 1.50, 2.82, 1.85, fill=pale, border=None)
        rect(slide, x + 0.18, 1.68, 0.055, 0.48, accent, rounded=False)
        txt(slide, x + 0.35, 1.62, 2.28, 0.42, value, size=23, bold=True, color=NAVY)
        txt(slide, x + 0.22, 2.14, 2.42, 1.1, label, size=11.6, color=INK)
    card(slide, 0.68, 3.63, 5.82, 2.05, fill=WHITE)
    txt(slide, 0.94, 3.82, 5.3, 0.3, "ПРОТОКОЛ CV", size=11, bold=True, color=TEAL)
    bullets(slide, 0.94, 4.18, 5.3, 1.35, [
        "Шесть фолдов по группам L1; считаем среднее и стандартное отклонение F1.",
        "Порог GOP подбирается только на train-части каждого фолда.",
        "Каждая фраза ровно один раз попадает в test.",
    ], size=13.2, spacing=4)
    card(slide, 6.68, 3.63, 5.96, 2.05, fill=WHITE)
    txt(slide, 6.94, 3.82, 5.4, 0.3, "ПОЧЕМУ МЕТРИКИ РАЗНЫЕ", size=11, bold=True, color=AMBER)
    bullets(slide, 6.94, 4.18, 5.45, 1.35, [
        "PER оценивает распознавание канонической речи на dev-clean.",
        "F1 оценивает детекцию размеченных ошибок на акцентированной речи L2.",
        "Полный прогон на 24 дикторах нужен для Э3 и порога тренажёра, а не для CV.",
    ], size=13.2, spacing=4)
    banner(slide, "Оба способа оцениваются на одних и тех же событиях, поэтому результаты GOP и CTC можно сравнивать напрямую.",
           y=5.98, fill=NAVY, size=13.2)
    slide.notes_slide.notes_text_frame.text = notes.get(15, "")

    # 7 — main results ------------------------------------------------------
    slide = new_slide(prs, 16, "РЕЗУЛЬТАТЫ", "Э1: главный результат")
    data = [
        ["Способ", "F1 CV", "Precision", "Recall", "Диагноз", "Insertion F1"],
        ["GOP 20 ч, r2, lpr", "0.2560 ± 0.0664", "0.1527", "0.8514", "0.0612", "0"],
        ["CTC 20 ч, 2 слоя", "0.3426 ± 0.0918", "0.2284", "0.7251", "0.4160", "0.0727"],
        ["CTC 100 ч, 2 слоя, 3 эпохи", "0.3631 ± 0.0938", "0.2531", "0.6782", "0.4385", "0.1051"],
    ]
    table(slide, data, 0.68, 1.52, 11.96, 2.95,
          col_widths=[2.86, 2.18, 1.62, 1.58, 1.58, 2.14], font_size=12.5, first_col_bold=True)
    stat(slide, 0.68, 4.76, 5.78, 1.20, "0.3631 ± 0.0938", "лучший F1: CTC100 · 2 слоя · 3 эпохи", accent=TEAL)
    stat(slide, 6.78, 4.76, 5.86, 1.20, "GOP: recall 0.8514",
         "При высоком recall точность ниже: precision 0.1527, диагноз 0.0612.", accent=AMBER)
    banner(slide, "CTC выше GOP во всех 6 фолдах — и по F1, и по точности диагноза.", y=6.15, fill=TEAL, size=15)
    slide.notes_slide.notes_text_frame.text = notes.get(16, "")

    # 13 — E2: quality by L1 group --------------------------------------------
    slide = new_slide(prs, 17, "Э2", "Качество по группам L1")
    txt(slide, 0.68, 1.36, 11.95, 0.42,
        "Каждый фолд оставляет все четыре диктора одной L1-группы в test; значения — F1 на этой группе.",
        size=14.0, color=INK)
    data = [
        ["Группа L1", "GOP 20 ч, r2, lpr", "CTC100 · 2 слоя · 3 эпохи", "CTC − GOP"],
        ["arabic", "0.1803", "0.2893", "+0.1090"],
        ["hindi", "0.2597", "0.3186", "+0.0589"],
        ["korean", "0.1821", "0.2679", "+0.0858"],
        ["mandarin", "0.2690", "0.3664", "+0.0974"],
        ["spanish", "0.2663", "0.3841", "+0.1178"],
        ["vietnamese", "0.3784", "0.5523", "+0.1739"],
        ["mean ± std", "0.2560 ± 0.0664", "0.3631 ± 0.0938", "—"],
    ]
    table(slide, data, 0.68, 1.92, 11.96, 3.52,
          col_widths=[2.05, 2.85, 3.75, 3.31], font_size=12.2, first_col_bold=True)
    bullets(slide, 0.68, 5.62, 11.95, 0.95, [
        "CTC100 выше GOP во всех шести фолдах: разница от +0.059 (hindi) до +0.174 (vietnamese).",
        "Труднее всего обоим способам даются корейская и арабская группы; лучший результат — на вьетнамской.",
    ], size=13.2, spacing=4)
    slide.notes_slide.notes_text_frame.text = notes.get(17, "")

    # 8 — GOP tuning --------------------------------------------------------
    slide = new_slide(prs, 18, "ЭКСПЕРИМЕНТЫ GOP", "Э4, Э5, Э8: что влияет на GOP")
    cards = [
        ("Э4  ·  ВАРИАНТ SCORE", "0.2563 / 0.2560 / 0.2554", "F1: posterior / lpr / lpr_freq",
         ["Различия между вариантами находятся в пределах разброса.", "Для практики достаточно простого LPR."], TEAL),
        ("Э5  ·  ПОРОГ ПО ФОНЕМАМ", "+0.023 F1", "0.2791 ± 0.0747 против 0.2560 ± 0.0664",
         ["Собственный порог для каждой фонемы повышает F1 на 0.023.", "Recall при этом немного снижается."], AMBER),
        ("Э8  ·  REALIGN", "0.2598 → 0.2589 → 0.2560", "F1 при realign = 0 / 1 / 2",
         ["Точность кадров на dev растёт: 0.102 → 0.873 → 0.896.", "F1 на L2 немного снижается: 0.2598 → 0.2560."], ROSE),
    ]
    for i, (title, value, label, lines, accent) in enumerate(cards):
        x = 0.68 + i * 4.02
        card(slide, x, 1.52, 3.82, 3.95, fill=WHITE)
        rect(slide, x + 0.20, 1.74, 0.07, 0.58, accent, rounded=False)
        txt(slide, x + 0.39, 1.70, 3.2, 0.35, title, size=11.3, bold=True, color=accent)
        txt(slide, x + 0.22, 2.30, 3.38, 0.82, value, size=22.5, bold=True, color=NAVY)
        txt(slide, x + 0.22, 3.10, 3.38, 0.52, label, size=11.5, color=MUTED)
        bullets(slide, x + 0.22, 3.82, 3.38, 1.35, lines, size=12.6, spacing=4)
    banner(slide, "Больше realign улучшает точность кадров на dev, но не F1 на L2.", y=5.82, fill=NAVY, size=15)
    slide.notes_slide.notes_text_frame.text = notes.get(18, "")

    # 15 — E6: architecture ---------------------------------------------------
    slide = new_slide(prs, 19, "Э6", "Э6: MLP против FrameBiLSTM")
    card(slide, 0.68, 1.52, 5.92, 2.18, fill=WHITE)
    txt(slide, 0.94, 1.70, 5.3, 0.38, "MLP · 256×256 · context=2", size=20, bold=True, color=NAVY)
    txt(slide, 0.94, 2.10, 5.3, 0.34, "20 ч · realign=2 · 3 эпохи · 126 248 параметров", size=11.6, color=MUTED)
    txt(slide, 0.94, 2.55, 2.8, 0.36, "dev val_acc 0.8962", size=14.2, bold=True, color=TEAL)
    txt(slide, 0.94, 2.97, 5.2, 0.42, "F1 CV 0.2560 ± 0.0664", size=19, bold=True, color=NAVY)
    card(slide, 6.72, 1.52, 5.92, 2.18, fill=WHITE)
    txt(slide, 6.98, 1.70, 5.3, 0.38, "FrameBiLSTM · 2 слоя × 256", size=20, bold=True, color=NAVY)
    txt(slide, 6.98, 2.10, 5.3, 0.34, "20 ч · realign=2 · 3 эпохи · 2 205 736 параметров", size=11.2, color=MUTED)
    txt(slide, 6.98, 2.55, 3.5, 0.36, "dev val_acc 0.7417 (лучшая 0.7558)", size=13.2, bold=True, color=AMBER)
    txt(slide, 6.98, 2.97, 5.2, 0.42, "F1 CV 0.2880 ± 0.0693", size=19, bold=True, color=GREEN)
    card(slide, 0.68, 3.96, 11.96, 1.80, fill=WHITE)
    txt(slide, 0.94, 4.13, 11.3, 0.30, "ЧТО ЭТО ЗНАЧИТ", size=11, bold=True, color=TEAL)
    bullets(slide, 0.94, 4.50, 11.45, 1.15, [
        "FrameBiLSTM читает кадры в двух направлениях и использует более широкий контекст, чем MLP с окном в пять кадров.",
        "Точность кадров на dev ниже, но F1 на L2 выше на 0.032: это разные критерии качества.",
        "FrameBiLSTM тяжелее: 2 205 736 параметров против 126 248; CNN не проверялся по решению команды.",
    ], size=12.7, spacing=4)
    banner(slide, "Итог Э6: архитектура меняет F1 на L2, хотя кадровая точность на dev становится ниже.",
           y=6.06, fill=NAVY, size=14)
    slide.notes_slide.notes_text_frame.text = notes.get(19, "")

    # 16 — E7: features and context -------------------------------------------
    slide = new_slide(prs, 20, "Э7", "Э7: признаки и ширина контекста GOP")
    data = [
        ["Вариант", "F1 CV", "dev val_acc"],
        ["базовая: MFCC+Δ+ΔΔ, context=2", "0.2560 ± 0.0664", "0.8962"],
        ["context = 0", "0.2567 ± 0.0666", "0.8950"],
        ["context = 1", "0.2569 ± 0.0670", "0.8946"],
        ["MFCC без Δ/ΔΔ", "0.2552 ± 0.0664", "0.8965"],
        ["log-mel 80 + Δ/ΔΔ", "0.2566 ± 0.0673", "0.8951"],
    ]
    table(slide, data, 0.68, 1.52, 7.20, 3.55,
          col_widths=[3.1, 2.2, 1.9], font_size=11.0, first_col_bold=True)
    card(slide, 8.12, 1.52, 4.52, 3.55, fill=WHITE)
    txt(slide, 8.36, 1.69, 4.0, 0.30, "ЧТО ПРОВЕРЯЛИ", size=11, bold=True, color=TEAL)
    bullets(slide, 8.36, 2.08, 4.05, 2.85, [
        "Ширину контекста: ноль или один соседний кадр вместо двух.",
        "Признаки: MFCC без Δ/ΔΔ или log-mel 80 полос с дельтами.",
        "Все варианты отличаются от базовой не более чем на 0.0017 F1 — это в пределах разброса.",
        "Вывод: признаки и контекст не дали значимого выигрыша; оставляем базовую 39-мерную конфигурацию.",
    ], size=12.0, spacing=5)
    banner(slide, "Э7: ни один вариант не улучшил F1 значимо — признаки и контекст вторичны по сравнению с архитектурой.",
           y=5.66, fill=TEAL, size=13.2)
    slide.notes_slide.notes_text_frame.text = notes.get(20, "")

    # 17 — E9: data and epochs -------------------------------------------------
    slide = new_slide(prs, 21, "Э9 · 2 СЛОЯ", "Э9: данные и эпохи CTC")
    txt(slide, 0.68, 1.36, 11.95, 0.42,
        "Двухслойная CTC: F1 на L2 в зависимости от объёма данных и числа эпох. Последняя строка — прирост от 8 эпох к 3.",
        size=14.0, color=INK)
    data = [
        ["Эпохи", "10 ч", "20 ч", "50 ч", "100 ч"],
        ["3 эпохи", "0.3185", "0.3426", "0.3549", "0.3631"],
        ["8 эпох", "0.3373", "0.3449", "0.3525", "0.3586"],
        ["Δ (8 − 3)", "+0.0188", "+0.0023", "−0.0024", "−0.0045"],
    ]
    table(slide, data, 0.68, 1.98, 7.20, 3.05,
          col_widths=[1.60, 1.40, 1.40, 1.40, 1.40], font_size=13.0, first_col_bold=True)
    card(slide, 8.20, 1.98, 4.44, 3.05, fill=WHITE)
    txt(slide, 8.44, 2.15, 3.95, 0.30, "КАК ЧИТАТЬ ТАБЛИЦУ", size=11, bold=True, color=TEAL)
    bullets(slide, 8.44, 2.54, 3.98, 2.30, [
        "По столбцам: больше часов — выше F1 на обеих строках.",
        "По строкам: 8 эпох лучше 3 только на 10 и 20 ч; на 50 и 100 ч — хуже.",
        "dev PER при 8 эпохах улучшился везде: 0.3291 → 0.1964.",
    ], size=12.2, spacing=5)
    banner(slide, "Главное: данные дают устойчивый рост F1; дополнительные эпохи — только на малых объёмах.",
           y=5.55, fill=TEAL, size=14)
    slide.notes_slide.notes_text_frame.text = notes.get(21, "")

    # 18 — E9: layers -----------------------------------------------------------
    slide = new_slide(prs, 22, "Э9", "Э9: сколько слоёв нужно CTC")
    data = [
        ["Данные", "Слоёв / эпох", "dev PER", "F1 CV"],
        ["20 ч", "2 слоя · 8 эпох", "0.2819", "0.3449 ± 0.0916"],
        ["20 ч", "3 слоя · 8 эпох", "0.2555", "0.3500 ± 0.0938"],
        ["100 ч", "2 слоя · 8 эпох", "0.1964", "0.3586 ± 0.0920"],
        ["100 ч", "3 слоя · 8 эпох", "0.1824", "0.3558 ± 0.0920"],
        ["100 ч", "2 слоя · 3 эпохи", "0.2246", "0.3631 ± 0.0938"],
    ]
    table(slide, data, 0.68, 1.52, 6.80, 3.45,
          col_widths=[1.15, 2.15, 1.5, 2.0], font_size=11.6, first_col_bold=True)
    card(slide, 7.80, 1.52, 4.84, 3.45, fill=WHITE)
    txt(slide, 8.04, 1.69, 4.25, 0.30, "ЧТО ВИДНО", size=11, bold=True, color=TEAL)
    bullets(slide, 8.04, 2.08, 4.35, 2.75, [
        "На 20 ч три слоя улучшают и dev PER, и F1: 0.3500 против 0.3449.",
        "На 100 ч три слоя снижают PER до 0.1824, но F1 немного ниже: 0.3558 против 0.3586.",
        "Лучший F1 остаётся у двух слоёв и трёх эпох: 0.3631.",
        "Для демо выбран вариант 3 слоя × 8 эпох из-за лучшего dev PER.",
    ], size=11.7, spacing=4)
    banner(slide, "Больше слоёв улучшает dev PER, но на L2-ARCTIC устойчивого роста F1 нет.",
           y=5.74, fill=NAVY, size=14)
    slide.notes_slide.notes_text_frame.text = notes.get(22, "")

    # 11 — PER vs F1 --------------------------------------------------------
    slide = new_slide(prs, 23, "ИНТЕРПРЕТАЦИЯ", "Почему dev PER и CV F1 расходятся?")
    card(slide, 0.68, 1.50, 5.82, 2.05, fill=BLUE_PALE, border=None)
    txt(slide, 0.94, 1.66, 5.2, 0.30, "РАЗНЫЕ ДОМЕНЫ", size=11, bold=True, color=BLUE)
    txt(slide, 0.94, 2.00, 5.2, 0.45, "dev-clean  ·  PER", size=20, bold=True, color=NAVY)
    bullets(slide, 0.94, 2.48, 5.25, 0.95, [
        "dev-clean — чистая речь носителей; измеряется распознавание канонической цепочки.",
    ], size=12.8, spacing=2)
    card(slide, 6.82, 1.50, 5.82, 2.05, fill=AMBER_PALE, border=None)
    txt(slide, 7.08, 1.66, 5.2, 0.30, "ДРУГОЙ ДОМЕН И ДРУГАЯ ЗАДАЧА", size=11, bold=True, color=AMBER)
    txt(slide, 7.08, 2.00, 5.2, 0.45, "L2-ARCTIC  ·  F1", size=20, bold=True, color=NAVY)
    bullets(slide, 7.08, 2.48, 5.25, 0.95, [
        "L2-ARCTIC — акцентированная речь; измеряется детекция размеченных ошибок.",
    ], size=12.8, spacing=2)
    txt(slide, 0.68, 3.81, 8, 0.32, "100 ч: три модели с разным бюджетом", size=13, bold=True, color=NAVY)
    vals = [("3 эпохи", "PER 0.2246", "F1 0.3631", TEAL), ("8 эпох", "PER 0.1964", "F1 0.3586", BLUE),
            ("3 слоя, 8 эпох", "PER 0.1824", "F1 0.3558", AMBER)]
    for i, (name, per, f1, accent) in enumerate(vals):
        x = 0.68 + i * 4.03
        card(slide, x, 4.22, 3.82, 1.28, fill=WHITE)
        rect(slide, x + 0.18, 4.42, 0.06, 0.82, accent, rounded=False)
        txt(slide, x + 0.37, 4.35, 3.2, 0.30, name, size=13, bold=True, color=NAVY)
        txt(slide, x + 0.37, 4.69, 3.2, 0.33, per, size=13.6, color=MUTED)
        txt(slide, x + 2.05, 4.34, 1.55, 0.42, f1, size=16, bold=True, color=accent, align=PP_ALIGN.RIGHT)
    banner(slide, "Лучший dev PER не означает лучший F1: выбирать модель только по dev PER недостаточно.",
           y=5.81, fill=NAVY, size=13.6)
    slide.notes_slide.notes_text_frame.text = notes.get(23, "")

    # 12 — error analysis ---------------------------------------------------
    slide = new_slide(prs, 24, "Э3", "Э3: трудные фонемы и группы L1")
    card(slide, 0.68, 1.50, 3.88, 3.15, fill=WHITE)
    txt(slide, 0.93, 1.68, 3.4, 0.32, "GOP  ·  худшие фонемы", size=13, bold=True, color=TEAL)
    bullets(slide, 0.93, 2.16, 3.4, 2.2, [("AH — F1 0.002", 0), ("M — F1 0.026", 0), ("F — F1 0.051", 0)],
            size=17, spacing=9)
    card(slide, 4.74, 1.50, 3.88, 3.15, fill=WHITE)
    txt(slide, 4.99, 1.68, 3.4, 0.32, "CTC100  ·  худшие фонемы", size=13, bold=True, color=BLUE)
    bullets(slide, 4.99, 2.16, 3.4, 2.2, [("M — F1 0.097", 0), ("OY — F1 0.127", 0), ("IY — F1 0.164", 0)],
            size=17, spacing=9)
    card(slide, 8.80, 1.50, 3.84, 3.15, fill=WHITE)
    txt(slide, 9.05, 1.68, 3.4, 0.32, "ГРУППЫ L1", size=13, bold=True, color=AMBER)
    bullets(slide, 9.05, 2.16, 3.35, 2.2, [
        "Худшие результаты — на корейской и арабской группах L1.",
        "Лучший результат — на вьетнамской группе.",
        "Состав и объём групп различаются, поэтому рейтинг L1 — ориентир.",
    ], size=13.0, spacing=6)
    card(slide, 0.68, 4.88, 11.96, 1.45, fill=TEAL_PALE, border=None)
    txt(slide, 0.94, 5.03, 11.3, 0.30, "ЧТО ЗНАЧИТ F1 ПО ФОНЕМЕ", size=11, bold=True, color=TEAL)
    txt(slide, 0.94, 5.34, 11.42, 0.90,
        "F1 по фонеме — качество детекции ошибок на всех появлениях этой фонемы: TP — ошибка найдена верно, FP — ложная тревога, FN — пропущенная ошибка. Precision = TP / (TP + FP), recall = TP / (TP + FN), F1 — их гармоническое среднее. Чем ниже F1, тем хуже модель находит ошибки с этой фонемой.",
        size=11.7, color=INK)
    txt(slide, 0.68, 6.56, 11.9, 0.32,
        "Полные матрицы «ожидали → прозвучало»: results/gop20_r2_error_analysis.json и results/ctc100_l2_error_analysis.json.",
        size=11.5, color=MUTED, align=PP_ALIGN.CENTER)
    slide.notes_slide.notes_text_frame.text = notes.get(24, "")

    # 21 — E3: typical confusion pairs ----------------------------------------
    slide = new_slide(prs, 25, "Э3", "Э3: типичные ошибки и диагнозы")
    txt(slide, 0.68, 1.36, 11.95, 0.42,
        "Что реально путают носители L2 (разметка L2-ARCTIC) и что GOP называет заменой на тех же данных.",
        size=14.0, color=INK)
    data = [
        ["Ожидалось → прозвучало", "Случаев"],
        ["Z → S", "1701"],
        ["DH → D", "1676"],
        ["IH → IY", "855"],
        ["D → пропуск", "729"],
        ["T → пропуск", "595"],
        ["R → пропуск", "591"],
        ["ER → AH", "550"],
        ["OW → AO", "389"],
    ]
    table(slide, data, 0.68, 1.94, 5.75, 3.55,
          col_widths=[4.2, 1.55], font_size=11.7, first_col_bold=True)
    card(slide, 6.70, 1.94, 5.94, 3.55, fill=WHITE)
    txt(slide, 6.94, 2.11, 5.4, 0.30, "ЧТО ЭТО ЗНАЧИТ ДЛЯ ДИАГНОЗА", size=11, bold=True, color=TEAL)
    bullets(slide, 6.94, 2.50, 5.45, 2.85, [
        "Чаще всего в разметке встречаются замены Z→S (1701), DH→D (1676) и IH→IY (855).",
        "GOP же чаще всего называет заменой AH: Z→AH — 1905 раз, DH→AH — 1900, R→AH — 1169.",
        "Поэтому точность диагноза GOP — 0.0612; у CTC100 она выше — 0.4385.",
    ], size=12.3, spacing=5)
    banner(slide, "Матрицы «ожидали → прозвучало» помогают выбирать, какие пары фонем показывать ученику в первую очередь.",
           y=5.74, fill=TEAL, size=13.0)
    slide.notes_slide.notes_text_frame.text = notes.get(25, "")

    # 22 — possible improvements ----------------------------------------------
    slide = new_slide(prs, 26, "УЛУЧШЕНИЯ", "Возможные улучшения по итогам экспериментов")
    txt(slide, 0.68, 1.35, 11.95, 0.45,
        "Эксперименты показывают, где улучшения дают эффект, а где его нет. Приоритеты — по результатам Э4–Э9.",
        size=14.0, color=INK)
    improvements = [
        ("01", "Выбирать модель по F1 на L2",
         "dev PER улучшался с эпохами и слоями, но F1 не рос. Ранняя остановка и подбор гиперпараметров по CV F1.", TEAL),
        ("02", "Развивать архитектуру, а не только признаки",
         "FrameBiLSTM дал +0.032 F1, а признаки и контекст в Э7 эффекта не дали. Проверить более сильные контекстные модели и ансамбль с CTC.", BLUE),
        ("03", "Улучшать диагностику GOP",
         "Точность диагноза 0.0612; пер-фонемные пороги уже дали +0.023 F1. Калибровка score и комбинирование с CTC для вставок.", AMBER),
        ("04", "Расширять данные и интерфейс",
         "Больше данных и акцентов с проверкой по L1-CV; в Gradio — выбор GOP/CTC, эталонные аудиозаписи и сохранение истории.", ROSE),
    ]
    for i, (number, title, body, accent) in enumerate(improvements):
        col = i % 2
        row = i // 2
        x = 0.68 + col * 6.06
        y = 1.95 + row * 1.95
        card(slide, x, y, 5.90, 1.80, fill=WHITE)
        txt(slide, x + 0.22, y + 0.18, 0.55, 0.40, number, size=20, bold=True, color=accent)
        txt(slide, x + 0.82, y + 0.20, 4.85, 0.40, title, size=15.0, bold=True, color=NAVY)
        txt(slide, x + 0.22, y + 0.74, 5.45, 0.92, body, size=12.1, color=INK)
    banner(slide, "Приоритет: CTC100 — основной кандидат по F1; GOP — интерпретируемый запасной вариант.",
           y=5.95, fill=TEAL, size=14.2)
    slide.notes_slide.notes_text_frame.text = notes.get(26, "")

    # 23 — final -------------------------------------------------------------
    slide = new_slide(prs, 27, "ФИНАЛ", "Итоги и демонстрация")
    card(slide, 0.68, 1.50, 6.55, 1.92, fill=NAVY, border=None)
    txt(slide, 0.93, 1.66, 5.9, 0.26, "ЗАПУСК НА CPU", size=10.5, bold=True, color=c("8BD5D1"))
    txt(slide, 0.93, 2.02, 6.05, 1.20,
        "uv run python app/app.py \\\n  --checkpoint checkpoints/ctc100_l3_e8/epoch8.pt \\\n  --cmudict data/raw/cmudict.dict",
        size=10.7, color=WHITE, font="Consolas")
    card(slide, 0.68, 3.62, 6.55, 2.28, fill=WHITE)
    txt(slide, 0.93, 3.80, 5.9, 0.30, "В GRADIO-ПРОТОТИПЕ", size=11, bold=True, color=TEAL)
    bullets(slide, 0.93, 4.20, 5.95, 1.55, [
        "Показывает эталонную цепочку фонем и принимает запись с микрофона или из файла.",
        "Выводит оценки и диагноз по фонемам, хранит историю и сравнивает попытки.",
        "Автоматически включает режим CTC при выборе CTC-чекпойнта.",
    ], size=12.3, spacing=4)
    stat(slide, 7.50, 1.50, 5.14, 1.92, "0.3631",
         "лучший F1: CTC100 · 2 слоя · 3 эпохи · std 0.0938",
         fill=TEAL_PALE, accent=TEAL, value_size=34, label_size=11.5)
    stat(slide, 7.50, 3.62, 5.14, 1.20, "0.2880", "лучший GOP-вариант: FrameBiLSTM",
         fill=WHITE, accent=AMBER, value_size=27, label_size=11.2)
    card(slide, 7.50, 4.98, 5.14, 0.92, fill=TEAL_PALE, border=None)
    txt(slide, 7.74, 5.08, 4.70, 0.72,
        "GOP — интерпретируемый запасной вариант; CTC — основной кандидат по F1.",
        size=12.4, bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
    slide.notes_slide.notes_text_frame.text = notes.get(27, "")

    return prs


def main() -> int:
    md = (ROOT / "docs" / "presentation.md").read_text(encoding="utf-8")
    notes = load_notes(md)
    prs = build(notes)
    if len(notes) != 27:
        print("WARNING: expected 27 speaker-note blocks, got", len(notes))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print(f"saved {OUT} ({len(prs.slides)} slides)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
