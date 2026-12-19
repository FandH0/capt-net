"""Самопроверка ядра GOP, CTC-декодирования и оценки на numpy, без GPU и данных.

Запуск::

    python scripts/selfcheck.py

Проверяет: признаки (mel/MFCC/Δ/CMVN), выравнивание (uniform + Витерби),
GOP-оценку и диагноз, CTC-декодирование и Левенштейна, а также общий модуль
оценки на синтетических данных.
"""
from __future__ import annotations

import os
import sys

import numpy as np

# Делаем пакет capt_net доступным без установки (src-layout).
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from capt_net import align, datasets, evaluate, features, gop, lexicon, recognize  # noqa: E402
from capt_net.config import FeatureConfig  # noqa: E402
from capt_net.types import Answer, GroundTruth, PhonemeVerdict  # noqa: E402

_PASSED = 0
_FAILED = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global _PASSED, _FAILED
    if cond:
        _PASSED += 1
        print(f"  ok  {name}")
    else:
        _FAILED += 1
        print(f"FAIL  {name}  {detail}")


def approx(a, b, tol=1e-5) -> bool:
    return bool(np.allclose(a, b, atol=tol, rtol=tol))


def make_log_post(frame_classes: list[int], k: int, conf: float = 0.95) -> np.ndarray:
    """Лог-апостериорные вероятности по разметке кадров (с «уверенностью»)."""
    t = len(frame_classes)
    p = np.full((t, k), (1.0 - conf) / (k - 1), dtype=np.float32)
    for i, c in enumerate(frame_classes):
        p[i, c] = conf
    return np.log(p)


def main() -> int:
    cfg = FeatureConfig()
    k = len(lexicon.ALL_PHONES)

    print("== lexicon ==")
    check("PHONEMES = 39", len(lexicon.PHONEMES) == 39)
    check("SIL первым", lexicon.ALL_PHONES[0] == "SIL")
    check("strip_stress", lexicon.strip_stress("AH0") == "AH")
    cmu = {"sheep": [["SH", "IY", "P"]], "ship": [["SH", "IH", "P"]]}
    check("sentence_to_phones", lexicon.sentence_to_phones(cmu, "sheep") == ["SH", "IY", "P"])
    try:
        lexicon.sentence_to_phones(cmu, "unknown-word")
        check("oov бросает KeyError", False)
    except KeyError:
        check("oov бросает KeyError", True)

    print("== features ==")
    fb = features.mel_filterbank(cfg.n_mels, cfg.n_fft, cfg.sample_rate, cfg.fmin, cfg.fmax)
    check("mel_filterbank shape", fb.shape == (80, cfg.n_fft // 2 + 1), str(fb.shape))
    check("mel_filterbank неотрицателен", np.all(fb >= 0) and np.isfinite(fb).all())

    t_sec = 1.0
    wave = (0.3 * np.sin(2 * np.pi * 220 * np.arange(int(cfg.sample_rate * t_sec)) / cfg.sample_rate)).astype(np.float32)
    logmel = features.log_mel_from_wave(wave, cfg)
    n_frames = 1 + (len(wave) - cfg.win_length) // cfg.hop_length
    check("log_mel shape", logmel.shape == (n_frames, cfg.n_mels), str(logmel.shape))
    check("log_mel dtype float16", logmel.dtype == np.float16)
    check("log_mel конечен", np.isfinite(logmel).all())

    mfcc = features.mfcc_from_logmel(logmel, cfg.n_mfcc)
    check("mfcc shape", mfcc.shape == (n_frames, cfg.n_mfcc), str(mfcc.shape))
    d1 = features.delta(mfcc, 1)
    check("delta shape", d1.shape == mfcc.shape and np.isfinite(d1).all())
    cmvn = features.cmvn(mfcc)
    check("cmvn mean~0", float(np.abs(cmvn.mean(axis=0)).max()) < 1e-3, str(cmvn.mean(axis=0)))
    check("cmvn std~1", approx(cmvn.std(axis=0), np.ones(cfg.n_mfcc), tol=1e-3))
    feats = features.frame_features(logmel, cfg)
    expected_dim = cfg.n_mfcc * (1 + int(cfg.use_delta) + int(cfg.use_delta2))
    check("frame_features dim", feats.shape[1] == expected_dim, str(feats.shape))

    print("== align ==")
    ua = align.uniform_alignment(10, 4)
    check("uniform length", len(ua) == 10)
    check("uniform использует все позиции", set(ua.tolist()) == {0, 1, 2, 3}, str(ua.tolist()))
    check("uniform неубывающая", bool(np.all(np.diff(ua) >= 0)))

    # Витерби должен восстановить известную сегментацию.
    seg = [0] * 5 + [1] * 6 + [2] * 4
    frame_classes = [lexicon.PHONE_TO_IDX[p] for p in ["IY", "T", "S"]]
    logp = make_log_post([frame_classes[i] for i in seg], k)
    va = align.viterbi_alignment(logp, [frame_classes[0], frame_classes[1], frame_classes[2]])
    check("viterbi length", len(va) == 15)
    check("viterbi восстанавливает границы", va.tolist() == seg, str(va.tolist()))
    check("viterbi начинается с 0 и кончается N-1", va[0] == 0 and va[-1] == 2)

    print("== gop (синтетика) ==")
    iy, ih, t_ = (lexicon.PHONE_TO_IDX[p] for p in ("IY", "IH", "T"))
    # Фразы «IY T»: 10 кадров на IY (из них 8 — IH), 10 кадров на T.
    frame_classes = [iy, iy] + [ih] * 8 + [t_] * 10
    logp = make_log_post(frame_classes, k)
    ph_ids = [iy, t_]
    ali = np.array([0] * 10 + [1] * 10, dtype=np.int64)
    idx_to_phone = lexicon.IDX_TO_PHONE

    scores = gop.compute_gop(logp, ali, ph_ids, variant="posterior")
    check("gop длина", len(scores) == 2, str(scores))
    check("IY оценён ниже T", scores[0] < scores[1], str(scores))

    ans = gop.build_answer(logp, ali, ph_ids, idx_to_phone, gop.GopConfig(variant="posterior", threshold=0.5))
    check("Answer тип", isinstance(ans, Answer))
    check("IY помечена ошибкой", ans.verdicts[0].is_error)
    check("T помечена нормой", not ans.verdicts[1].is_error)
    check("диагноз IY -> IH", ans.verdicts[0].predicted_phone == "IH", ans.verdicts[0].diagnosis)

    print("== evaluate ==")
    truth = GroundTruth(phonemes=["IY", "T"], is_error=[True, False], actual=["IH", None], l1="ru")
    m = evaluate.evaluate(ans, truth)
    check("precision=1", m["precision"] == 1.0, str(m))
    check("recall=1", m["recall"] == 1.0, str(m))
    check("f1=1", m["f1"] == 1.0, str(m))
    check("diagnosis_accuracy=1", m["diagnosis_accuracy"] == 1.0, str(m))

    # Ложная тревога: занижаем порог так, чтобы T тоже пометилась ошибкой.
    ans2 = gop.build_answer(logp, ali, ph_ids, idx_to_phone, gop.GopConfig(variant="posterior", threshold=1.1))
    m2 = evaluate.evaluate(ans2, truth)
    check("fp посчитан", m2["fp"] == 1 and m2["tp"] == 1, str(m2))

    # Вставки: способ 2 вернул лишний звук "S", в эталоне он тоже есть.
    truth_ins = GroundTruth(phonemes=["IY"], is_error=[False], actual=[None],
                            insertions=["S"], l1="ru")
    ans_ins2 = Answer(verdicts=[PhonemeVerdict("IY", False, 1.0)], insertions=["S"])
    m_ins = evaluate.evaluate(ans_ins2, truth_ins)
    check("вставка TP", m_ins["ins_tp"] == 1 and m_ins["tp"] == 1 and m_ins["f1"] == 1.0, str(m_ins))
    ans_no_ins = Answer(verdicts=[PhonemeVerdict("IY", False, 1.0)], insertions=[])
    m_no_ins = evaluate.evaluate(ans_no_ins, truth_ins)
    check("пропущенная вставка = FN", m_no_ins["fn"] == 1 and m_no_ins["ins_fn"] == 1, str(m_no_ins))

    print("== select_threshold ==")
    thr, f1 = gop.select_threshold([0.9, 0.95, 0.1, 0.2, 0.8], [False, False, True, True, False])
    check("threshold подобрался", isinstance(thr, float) and f1 == 1.0, f"{thr=} {f1=}")

    print("== datasets ==")
    l1s = ["ar", "es", "hi", "ko", "zh", "ru"]
    speakers = [f"{l1}{i}" for l1 in l1s for i in range(4)]
    l1_of = {s: s[:2] for s in speakers}
    folds = datasets.l1_folds(speakers, l1_of)
    check("6 фолдов по L1", len(folds) == 6, str(len(folds)))
    check("в каждом фолде 4 тестовых", all(len(f["test"]) == 4 for f in folds))
    check("в каждом фолде 20 обучающих", all(len(f["train"]) == 20 for f in folds))
    check("тест/обучение не пересекаются",
          all(set(f["test"]).isdisjoint(f["train"]) for f in folds))

    truths_fold = [GroundTruth(phonemes=["IY"], is_error=[True], actual=["IH"],
                               l1=s[:2], speaker=s, utt_id=s) for s in speakers]
    tf = datasets.split_truth_folds(truths_fold)
    check("split_truth_folds 6 фолдов", len(tf) == 6, str(len(tf)))
    check("split_truth_folds 4/20", all(len(f["test"]) == 4 and len(f["train"]) == 20 for f in tf))
    check("L2ARCTIC_L1", len(datasets.L2ARCTIC_L1) == 24
          and len(set(datasets.L2ARCTIC_L1.values())) == 6)
    check("cmu_arctic_speaker", datasets.cmu_arctic_speaker("cmu_us_bdl_arctic") == "bdl")
    utt_id_cmu, text_cmu = datasets.parse_cmu_arctic_data_line('( arctic_a0001 "hello world" )')
    check("txt.done.data", utt_id_cmu == "arctic_a0001" and text_cmu == "hello world",
          f"{utt_id_cmu=} {text_cmu=}")

    print("== truth ==")
    ann = datasets.parse_l2arctic_labels(
        ["D", "IH1", "AH,AO*,s", "sil,IH,a", "T,sil,d", "sil", "IH,err,s"]
    )
    check("l2arctic phonemes", ann.phonemes == ["D", "IH", "AH", "T", "IH"], str(ann.phonemes))
    check("l2arctic is_error", ann.is_error == [False, False, True, True, True], str(ann.is_error))
    check("l2arctic actual", ann.actual == [None, None, "AO", None, None], str(ann.actual))
    check("l2arctic insertions", ann.insertions == ["IH"], str(ann.insertions))

    try:
        from praatio import textgrid  # noqa: F401
        _has_praatio = True
    except Exception:  # noqa: BLE001
        _has_praatio = False

    if _has_praatio:
        tg_text = '''File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0
xmax = 1
tiers? <exists>
size = 1
item []:
    item [1]:
        class = "IntervalTier"
        name = "phones"
        xmin = 0
        xmax = 1
        intervals: size = 2
        intervals [1]:
            xmin = 0
            xmax = 0.5
            text = "AH0"
        intervals [2]:
            xmin = 0.5
            xmax = 1
            text = "AH,AO*,s"
'''
        pth = os.path.join(REPO, "_tmp_l2arctic.TextGrid")
        try:
            with open(pth, "w", encoding="utf-8") as f:
                f.write(tg_text)
            ann2 = datasets.parse_l2arctic_annotation(pth)
        finally:
            if os.path.exists(pth):
                os.remove(pth)
        check("l2arctic TextGrid",
              ann2.phonemes == ["AH", "AH"] and ann2.is_error == [False, True]
              and ann2.actual == [None, "AO"], str(ann2))

    gt = GroundTruth(phonemes=["IY", "T"], is_error=[True, False], actual=["IH", None],
                     insertions=["S", None], l1="ru", speaker="s1", utt_id="u1")
    pth = os.path.join(REPO, "_tmp_truth.csv")
    try:
        datasets.write_truth_manifest(pth, [gt])
        back = datasets.read_truth_manifest(pth)
    finally:
        if os.path.exists(pth):
            os.remove(pth)
    check("truth manifest round-trip",
          back[0].utt_id == "u1" and back[0].is_error == [True, False]
          and back[0].actual == ["IH", None]
          and back[0].insertions == ["S", None], str(back[0]))

    pp = evaluate.pool_per_phoneme([
        {"per_phoneme": {"IH": {"tp": 1, "fp": 0, "fn": 0, "diag_correct": 1, "diag_total": 1}}},
        {"per_phoneme": {"IH": {"tp": 1, "fp": 0, "fn": 1, "diag_correct": 0, "diag_total": 1}}},
    ])
    check("pool_per_phoneme",
          pp["IH"]["tp"] == 2 and pp["IH"]["fn"] == 1 and abs(pp["IH"]["recall"] - 2 / 3) < 1e-9, str(pp))

    print("== recognize (CTC) ==")
    def onehot_log(idx_list: list[int], c: int) -> np.ndarray:
        lp = np.full((len(idx_list), c), -10.0, dtype=np.float32)
        for t, i in enumerate(idx_list):
            lp[t, i] = 0.0
        return lp

    aa, b, blank = recognize.CTC_IDX["AA"], recognize.CTC_IDX["B"], recognize.BLANK_IDX
    lp = onehot_log([aa, aa, blank, aa, b, b], recognize.NUM_CTC_CLASSES)
    dec = recognize.greedy_decode(lp)
    check("greedy_decode", dec == ["AA", "AA", "B"], str(dec))

    ops = recognize.levenshtein_align(["IY", "T"], ["IH", "T"])
    check("levenshtein sub+match", [o[0] for o in ops] == ["sub", "match"], str(ops))
    ins_ops = recognize.levenshtein_align(["IY"], ["IY", "S"])
    check("levenshtein ins", [o[0] for o in ins_ops] == ["match", "ins"], str(ins_ops))
    del_ops = recognize.levenshtein_align(["IY", "T"], ["IY"])
    check("levenshtein del", [o[0] for o in del_ops] == ["match", "del"], str(del_ops))

    ans_ctc = recognize.build_answer_from_chains(["IY", "T", "S"], ["IH", "T"])
    check("ctc sub+del",
          ans_ctc.verdicts[0].is_error and ans_ctc.verdicts[0].predicted_phone == "IH"
          and not ans_ctc.verdicts[1].is_error and ans_ctc.verdicts[2].is_error
          and len(ans_ctc.insertions) == 0, str(ans_ctc))
    ans_ins = recognize.build_answer_from_chains(["IY"], ["IY", "S"])
    check("ctc insertions", ans_ins.insertions == ["S"] and not ans_ins.verdicts[0].is_error,
          str(ans_ins.insertions))

    print(f"\nИтог: {_PASSED} ok, {_FAILED} fail")
    return 1 if _FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
