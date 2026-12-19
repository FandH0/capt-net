# API пакета `capt_net`

Пакет расположен в `src/capt_net/` (схема src-layout). Импорт: `import capt_net`.
Ниже — публичный интерфейс по модулям.

## capt_net.types — общий формат ответа

```python
@dataclass
class PhonemeVerdict:
    phoneme: str
    is_error: bool
    score: float
    diagnosis: str = ""
    predicted_phone: str | None = None

@dataclass
class Answer:
    verdicts: list[PhonemeVerdict]
    insertions: list[str] = []

@dataclass
class GroundTruth:
    phonemes: list[str]
    is_error: list[bool]
    actual: list[str | None] = []      # None = неизвестно
    l1: str = "unknown"
    speaker: str = ""
    utt_id: str = ""
    insertions: list[str | None] = []  # лишние звуки (None = не опознан)
```

## capt_net.config — конфигурация признаков

```python
@dataclass
class FeatureConfig:
    sample_rate: int = 16000
    n_fft: int = 512
    win_length: int = 400
    hop_length: int = 160
    n_mels: int = 80
    fmin: float = 80.0
    fmax: float = 7600.0
    preemphasis: float = 0.97
    n_mfcc: int = 13
    input_kind: str = "mfcc"       # "mfcc" | "logmel"
    use_delta: bool = True
    use_delta2: bool = True
    cmvn: bool = True
    cache_dtype: str = "float16"
    # методы: to_dict(), from_dict(d), save(path), load(path)
```

## capt_net.lexicon — фонемы и CMUdict

Константы: `PHONEMES` (39), `SIL`, `ALL_PHONES` (40), `PHONE_TO_IDX`,
`IDX_TO_PHONE`.

```python
strip_stress("AH0") -> "AH"
is_vowel(phone) -> bool
parse_cmudict(path) -> dict[str, list[list[str]]]
word_to_phones(cmudict, word) -> list[str]
sentence_to_phones(cmudict, sentence, *, drop_oov=False) -> list[str]
```

## capt_net.features — признаки (numpy)

```python
hz_to_mel(hz) / mel_to_hz(mel)
mel_filterbank(n_mels, n_fft, sample_rate, fmin=80.0, fmax=None) -> ndarray
preemphasis(wave, coef) -> ndarray
stft_power(wave, cfg) -> ndarray                       # (T, n_fft//2+1)
log_mel_from_wave(wave, cfg, floor=1e-10) -> ndarray   # (T, n_mels) float16
mfcc_from_logmel(logmel, n_mfcc) -> ndarray
delta(feats, order=1, width=2) -> ndarray
cmvn(feats) -> ndarray
frame_features(logmel, cfg) -> ndarray                  # вход модели
load_wave(path, sample_rate=16000) -> ndarray           # нужен librosa
resample_mono(wave, orig_sr, target_sr=16000) -> ndarray
trim_silence(wave, sample_rate, *, top_db=35.0, pad_ms=30.0,
             frame_ms=25.0, hop_ms=10.0) -> ndarray
wave_to_logmel(wave, orig_sr, cfg, *, trim=False,
               trim_top_db=35.0, trim_pad_ms=30.0) -> ndarray
cache_dir_name(cfg) -> str
logmel_path(cache_dir, utt_id) -> str
save_logmel(cache_dir, utt_id, logmel) -> str
load_logmel(cache_dir, utt_id) -> ndarray
```

## capt_net.align — выравнивание

```python
uniform_alignment(n_frames, n_phones) -> ndarray            # позиции (T,)
viterbi_alignment(log_posteriors, phoneme_ids, min_frames=1) -> ndarray
alignment_to_frame_labels(alignment, phoneme_ids) -> ndarray # классы кадров
```

## capt_net.gop — способ 1

```python
@dataclass
class GopConfig:
    variant: str = "lpr"               # posterior | lpr | lpr_freq
    threshold: float | None = None
    per_phoneme: dict[str, float] | None = None
    priors: dict[str, float] | None = None

compute_gop(log_posteriors, alignment, phoneme_ids, variant="lpr", priors=None) -> list[float]
segment_actual(log_posteriors, alignment, phoneme_ids, idx_to_phone, position) -> str
build_answer(log_posteriors, alignment, phoneme_ids, idx_to_phone, config) -> Answer
select_threshold(scores, is_error, n_steps=200) -> (threshold, f1)
```

## capt_net.recognize — способ 2 (CTC)

Константы: `BLANK_IDX = 0`, `CTC_PHONES`, `NUM_CTC_CLASSES = 40`, `CTC_IDX`.

```python
greedy_decode(log_probs, blank=0) -> list[str]
levenshtein_align(a, b) -> list[tuple[op, exp, rec]]   # op: match|sub|del|ins
build_answer_from_chains(expected, recognized) -> Answer
```

## capt_net.evaluate — метрики

```python
evaluate(predicted: Answer, truth: GroundTruth) -> dict
pool(results: list[dict]) -> dict
evaluate_many(pairs: list[tuple[Answer, GroundTruth]]) -> dict   # + per_l1
pool_per_phoneme(results: list[dict]) -> dict
```

`evaluate` возвращает `tp/fp/fn` (включая вставки), `precision/recall/f1`,
`diagnosis_accuracy`, `ins_tp/ins_fp/ins_fn`, `insertion_precision/recall/f1`,
`per_phoneme`.

## capt_net.datasets — загрузчики и разметка

```python
@dataclass
class Utterance:
    utt_id: str; wav_path: str; text: str
    speaker: str = ""; l1: str = ""; phones: list[str] = []

read_manifest(path) -> list[Utterance]
write_manifest(path, utterances) -> None
annotate_phones(utterances, cmudict, *, drop_oov=False) -> list[Utterance]
iter_librispeech(root, subset) -> list[Utterance]
speakers_by_l1(utterances) -> dict[str, str]
l1_folds(speakers, l1_of) -> list[dict]
read_truth_manifest(path) -> list[GroundTruth]
write_truth_manifest(path, truths) -> None
split_truth_folds(truths) -> list[dict]
parse_l2arctic_annotation(path, tier_name="phones") -> L2ArcticAnnotation
parse_l2arctic_labels(labels) -> L2ArcticAnnotation
read_l2arctic_textgrid(path, tier_name="phones") -> list[str]
iter_cmu_arctic(root, *, prefixed_ids=True) -> list[Utterance]
iter_l2arctic(root, *, annotated_only=False) -> list[Utterance]
read_l2arctic_truth(root) -> list[GroundTruth]
cmu_arctic_speaker(dirname) -> str
parse_cmu_arctic_data_line(line) -> tuple[str, str] | None
L2ARCTIC_L1: dict[str, str]          # диктор -> L1 (24 диктора, 6 языков)

@dataclass
class L2ArcticAnnotation:
    phonemes: list[str]                 # ожидаемые фонемы
    is_error: list[bool]
    actual: list[str | None]            # что прозвучало при замене
    insertions: list[str | None]        # лишние звуки (sil,PPL,a)
```

## capt_net.inference — загрузка чекпойнта и инференс способа 1

```python
load_checkpoint(path, device="cpu") -> (model, feature_config, phones, idx_to_phone)
log_posteriors(model, feats, device, batch=4096) -> ndarray   # (T, C)
answer_from_logmel(model, logmel, phonemes, feature_config, gop_config, device) -> Answer
```

## capt_net.inference_ctc — инференс способа 2 (CTC)

```python
load_checkpoint(path, device="cpu") -> (model, feature_config)
decode_logmel(model, logmel, feature_config, device="cpu") -> list[str]
answer_from_logmel(model, logmel, phonemes, feature_config, device="cpu") -> Answer
```

## capt_net.models — модели (PyTorch)

```python
class FrameClassifier(input_dim, hidden_dims, num_classes, context=0, dropout=0.0)
class BiLSTM(input_dim, hidden_dim, num_layers=2, dropout=0.0)
class PhonemeCTC(input_dim, hidden_dim, num_classes, num_layers=2, dropout=0.0)
splice_context(x, context) -> Tensor
count_parameters(model) -> int
```

## capt_net.cli

```python
main(argv=None) -> int   # точка входа консольной команды `capt-net`
```
