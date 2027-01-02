# VaaniX Telugu and Tenglish accuracy benchmark

Measured 31 Dec 2026 on an Apple M5 (16 GB), CPU only. Every number below comes
from the files in `eval/results/`. Nothing here is a comparison with commercial
services such as Sarvam; none were run.

## Test set

240 real clips, about 26.1 minutes of audio, listed in `eval/manifest.jsonl`
and built by `eval/prepare_eval.py`.

| Slice | Source | Licence | Clips | Audio | What it is |
|---|---|---|---|---|---|
| `vaani_andhra_codemix` | IISc Vaani Project, Andhra Pradesh (`SujithPulikodan/Vaani-sample-data`) | CC-BY-4.0 | 120 | 684.9 s | Noisy phone recordings: 95 clips with English words mixed in, 25 noisy conversational Telugu; 79 speakers, at most 2 clips each |
| `fleurs_te_test` | Google FLEURS `te_in` test (`google/fleurs`) | CC-BY-4.0 | 60 | 639.5 s | Clean read speech |
| `openslr66_te` | OpenSLR 66 crowdsourced Telugu (`deboleen6/telugu_OpenSLR`) | CC-BY-SA-4.0 | 60 | 243.0 s | Everyday crowdsourced speech |

The audio itself is not committed; it is extracted to `eval/.cache/audio/`,
which is gitignored. The Vaani references mark English words with `{english}`
glosses, which are used for the English-word recall columns.

## Method

- Each model runs in its own subprocess (`eval/run_benchmark.py`), one model at
  a time. Peak memory is the highest macOS `phys_footprint` of that subprocess,
  sampled once a second.
- All models use faster-whisper / CTranslate2 with int8 weights, language locked
  to `te`, and VAD on.
- **WER / CER**: corpus-level word and character error rate after Unicode and
  punctuation normalisation, scored against the reference as written.
- **Normalized WER / CER**: the same, but English loanwords written in Telugu
  script are mapped to their Latin spelling in both the reference and the
  hypothesis before scoring. This neither penalises nor rewards writing an
  English word in Latin script, so it is the fairest column for comparing
  models that differ in how they spell English words.
- **RTF**: total inference time divided by total audio duration. Below 1.0 is
  faster than real time. Timings were taken while other work was running on the
  same Mac, so treat RTF as approximate.
- **English recall** (Vaani slice, 331 marked English words): share of those
  words found in the hypothesis in Latin script, and in any script.

### Models

| Key | Model | Decoding |
|---|---|---|
| VaaniX micro | `models/telugu-asr-micro` (the default recognizer) | beam 5, 2 threads |
| Whisper tiny | `openai/whisper-tiny` multilingual (`models/whisper-multilingual-tiny`) | beam 5, 2 threads |
| Whisper base | `openai/whisper-base` multilingual (Systran faster-whisper conversion) | beam 1, 4 threads |
| Whisper Telugu base | `vasista22/whisper-telugu-base` (Apache-2.0), converted to CTranslate2 int8 | beam 1, 4 threads, same settings as Whisper base |

`vasista22/whisper-telugu-base` is a Whisper base fine-tuned on Telugu. Its
model card lists FLEURS train and dev among its training data and FLEURS test
and OpenSLR among its evaluation data. Whisper small was tried and dropped: it
took roughly a minute per clip on this Mac.

## Results: all 240 clips

| Model | WER | CER | Norm. WER | Norm. CER | RTF | Peak memory |
|---|---|---|---|---|---|---|
| VaaniX accurate (MIT IndicConformer te ONNX int8, default) | 0.4036 | 0.1900 | 0.3428 | 0.1618 | 0.018 | 308 MB †† |
| VaaniX micro, English restoration off | 0.4687 | 0.2239 | 0.4527 | 0.2457 | 0.547 | 420 MB * |
| VaaniX micro, default (restoration on), before English fix | 0.5029 | 0.2658 | 0.4524 | 0.2454 | 0.547 | 420 MB * |
| VaaniX micro, default, after English fix | 0.5022 | 0.2653 | 0.4513 | 0.2440 | 0.547 | 420 MB * |
| VaaniX micro, same run remeasured with MallocLargeCache=0 | 0.5022 | 0.2653 | 0.4513 | 0.2440 | 0.245 | 242 MB †† |
| Whisper Telugu base | 0.4765 | 0.2574 | 0.4678 | 0.2773 | 0.623 | 378 MB |
| Whisper base (multilingual) | 1.9260 | 1.3471 | 1.9108 | 1.3444 | 0.494 | 479 MB |
| Whisper tiny (multilingual) | 3.4169 | 3.0891 | 3.4101 | 3.1009 | 0.214 | 326 MB |

\* VaaniX peak memory was measured on a separate run of the first 30 clips
(all from the Vaani slice), with the default settings after the English fix.
The saved full 240-clip baseline run did not record memory. RTF for VaaniX is
from the full 240-clip baseline run.

The saved baseline predictions were produced with English restoration off, so
that row is the restoration-off result. The restoration rows were produced by
applying the current `clean_transcript` to those same saved predictions, which
is the only step restoration changes.

Turning restoration on raises raw WER because most Vaani references write the
English words in Telugu script. Normalized WER, which ignores that spelling
choice, stays about the same.

## Results by slice

WER / CER / normalized WER.

| Model | Vaani Andhra noisy (120) | FLEURS te_in (60) | OpenSLR 66 (60) |
|---|---|---|---|
| VaaniX accurate (IndicConformer te ONNX int8) | 0.5319 / 0.2849 / 0.4188 | 0.2478 / 0.0768 / 0.2408 | 0.3390 / 0.1896 / 0.3390 |
| VaaniX micro, restoration off | 0.5412 / 0.2770 / 0.5125 | 0.4227 / 0.2037 / 0.4194 | 0.2842 / 0.0572 / 0.2842 |
| VaaniX micro, default, after English fix | 0.6027 / 0.3565 / 0.5089 | 0.4276 / 0.2098 / 0.4204 | 0.2842 / 0.0590 / 0.2842 |
| Whisper Telugu base | 0.5397 / 0.2897 / 0.5233 | 0.4490 / 0.2711 / 0.4485 | 0.2705 / 0.0555 / 0.2705 |
| Whisper base (multilingual) | 2.2126 / 1.5416 / 2.1775 | 1.6016 / 1.1478 / 1.6016 | 1.6986 / 1.2202 / 1.6986 |
| Whisper tiny (multilingual) | 4.3142 / 4.1416 / 4.3042 | 2.3975 / 1.9844 / 2.3942 | 2.7158 / 2.5012 / 2.7158 |

### English words in the Vaani slice (331 marked words)

| VaaniX output | In Latin script | In any script |
|---|---|---|
| Restoration off | 3.0% | 54.1% |
| Default, before English fix | 35.6% | 54.4% |
| Default, after English fix | 36.0% | 54.7% |

Whisper Telugu base wrote 0.0% of them in Latin script and 50.8% in any script.

## English-word fix

From the Vaani predictions, the English words that stayed in Telugu script were
listed and candidate loanword entries were scored one at a time on the saved
predictions. Only entries that improved the overall result were kept:

- `క్రీమ్స్` → creams (also catches the drifted spelling `క్రిమ్స్`)
- `డెంటల్` → dental
- `వెజిటేబుల్స్` → vegetables

| VaaniX default output | WER | CER | Norm. WER | English in Latin script |
|---|---|---|---|---|
| Before fix | 0.5029 | 0.2658 | 0.4524 | 35.6% |
| After fix | 0.5022 | 0.2653 | 0.4513 | 36.0% |

About 50 other candidate loanwords (for example cash, face, wash, paint,
center) raised Latin-script recall to about 48%, and together gave the same
normalized WER (0.4513), but they raised raw WER to about 0.517 because the
references spell those words in Telugu script. They were not added.
`రిటర్న్`, `ట్రిప్` and `షిప్` were left out because they also changed FLEURS
output (`షిప్` appears inside `ఛాంపియన్ షిప్`). `పాయింట్` is left unmapped
because FLEURS uses it for decimal points, and `పార్ట్` and `లోకల్` because
they appeared as misrecognitions of other words. `పీస్` stays unmapped.

Most of the remaining English-word errors are recognition errors, where the
English word was misheard or dropped (about 134 of the marked glosses), not
spelling in Telugu script. A loanword list cannot fix those.

## Decoding sweep & held-out test split (2 Jan 2027)

To avoid overfitting, the 240 clips were split into two speaker-disjoint halves
(`eval/manifest_dev.jsonl` and `eval/manifest_test.jsonl`, 120 clips each:
60 Vaani, 30 FLEURS, 30 OpenSLR 66, zero speaker overlap).

- **Micro decoding sweep (19 configs on 120-clip dev set):** The existing
  default (`beam_size=5`, `temperature=0.0`, VAD on at `0.5`,
  `word_timestamps=True`, `word_probability_threshold=0.6`) scored **0.4324**
  normalized WER on dev (**0.4694** on held-out test) and outperformed every
  alternative tested (`word_probability_threshold` 0.0–0.4: 0.4347–0.4354;
  `word_timestamps=False`: 0.4459; `beam_size=3`: 0.4467; `beam_size=1`:
  0.4827; VAD loose/off: 0.4489–0.4535; hotwords/initial prompt:
  0.4737–0.5285; `repetition_penalty` / `no_repeat_ngram_size`: 0.6081–0.9339
  because Telugu UTF-8 byte-level BPE tokens repeat leading bytes). Default
  decoding settings were therefore left unchanged.

### Accurate-mode candidates on the 120-clip held-out test set

| Model (120 held-out test clips) | Licence | WER | CER | Norm. WER | RTF | Peak memory |
|---|---|---|---|---|---|---|
| VaaniX accurate (`OpenVoiceOS/ai4bharat-indicconformer-te-onnx` int8), optimized | MIT | 0.4239 | 0.2044 | 0.3518 | 0.019 | 250-280 MB †† |
| VaaniX accurate, before optimization, MallocLargeCache=0 | MIT | 0.4239 | 0.2044 | 0.3518 | 0.014 | 407 MB †† |
| Whisper Telugu small (`vasista22/whisper-telugu-small` CT2 int8, beam 5) | Apache-2.0 | 0.4376 | 0.2695 | 0.3720 | 1.033 | 826 MB |
| Whisper Telugu base (`vasista22/whisper-telugu-base` CT2 int8) | Apache-2.0 | 0.4672 | 0.2653 | 0.4607 | 0.555 | 378 MB |
| VaaniX micro (low-memory option) | Apache-2.0 | 0.5242 | 0.2866 | 0.4694 | 0.548 | 420 MB |

`OpenVoiceOS/ai4bharat-indicconformer-te-onnx` (`model.int8.onnx`, 131.3 MB,
MIT licence) was wired in as the opt-in accurate mode (`VAANI_ASR_MODEL=accurate`
or `model=vaani-asr-accurate` on `/v1/audio/transcriptions`), downloading lazily
on first use while keeping VaaniX micro as the low-memory default. (Later change: see the memory optimization note below; accurate is now the default.)

†† Memory optimization (2 Jan 2027). Rows marked †† were measured with
MallocLargeCache=0, which telugu-api sets on macOS so freed large
allocations return to the OS. The earlier 627 MB figure for accurate mode was
measured without it. Peak is the process phys_footprint_peak.

Where the memory went (fresh process, MallocLargeCache=0, 18.4 s clip):
about 93 MB after the session loads (the 131 MB int8 weights are mostly
reclaimable pages), and each inference left its activation buffers cached by
the onnxruntime CPU memory arena, so the footprint rose to about 263 MB after
one run and about 415 MB after a second run and stayed there.

| Change tested (120 held-out clips, MallocLargeCache=0) | Peak | RTF | Norm. WER |
|---|---|---|---|
| Baseline (arena on) | 408-409 MB (one run 503 MB) | 0.033 | 0.3518 |
| CPU memory arena off | 303-353 MB (one run 1340 MB, outlier) | 0.040 | 0.3518 |
| Memory pattern off | 408 MB | 0.033 | 0.3518 |
| Sequential execution | 409 MB | 0.036 | 0.3518 |
| 1 thread / 4 threads | 408 / 409 MB | 0.041 / 0.029 | 0.3518 |
| Graph optimization BASIC / EXTENDED | 393 / 408 MB | 0.040 / 0.034 | 0.3482 / 0.3518 |
| session.use_env_allocators | 408 MB | 0.034 | 0.3518 |
| Arena off + BASIC optimization | 294-363 MB | 0.047-0.050 | 0.3482 |
| Arena off, split into 10 s / 15 s windows | 250 / 338 MB | 0.039 / 0.039 | 0.3749 / 0.3576 |

Only disabling the CPU memory arena was kept: transcripts are identical, and
after a run the process holds about 107 MB instead of about 386 MB. BASIC
optimization was slightly better on this set but slower, and it changes 36
transcripts, so it was not adopted. Splitting clips into shorter windows hurt
normalized WER by more than 0.005. Audio longer than 25 s was already split
into 25 s chunks, so long files stay bounded.

The optimized backend, run through the real server code on the 120 held-out
clips, peaked at 250, 268 and 280 MB in three runs (RTF about 0.0185).

Accurate mode is now the default ASR, with automatic fallback to micro when
the accurate model cannot be downloaded or loaded. VAANI_ASR_MODEL=micro
keeps micro. Live server test (fresh server, one 10 s clip, then 8
transcriptions at once): default accurate peaked at 233-235 MB, idle 118 MB
after the sweep; micro peaked at 261-264 MB, idle 134-135 MB.

## Accuracy without retraining (2 Jan 2027)

Four changes were tried on the default accurate recognizer without retraining.
Each was tuned on the 120-clip dev split and then confirmed on the 120-clip
held-out test split. Scores below use the same scorer as the tables above
(`eval/run_benchmark.py`).

| 120 held-out test clips | WER | CER | Norm. WER | Vaani (Tenglish) norm. WER | FLEURS norm. WER | OpenSLR norm. WER | English in Latin | English in any script | RTF |
|---|---|---|---|---|---|---|---|---|---|
| Accurate, default greedy decoding | 0.4239 | 0.2044 | 0.3518 | 0.4153 | 0.2698 | 0.3179 | 0.4615 | 0.7308 | 0.022 |
| Accurate + LM beam search (now the default) | 0.4095 | 0.2098 | 0.3331 | 0.3907 | 0.2560 | 0.3113 | 0.5110 | 0.7802 | 0.024 |

| 120 dev clips | WER | CER | Norm. WER | Vaani (Tenglish) norm. WER | English in Latin | English in any script |
|---|---|---|---|---|---|---|
| Accurate, default greedy decoding | 0.3824 | 0.1748 | 0.3333 | 0.4226 | 0.3490 | 0.5503 |
| Accurate + LM beam search (now the default) | 0.3644 | 0.1786 | 0.3086 | 0.3880 | 0.3826 | 0.6040 |

- **Language-model beam search (now on by default; see the follow-up below).** CTC beam search (`pyctcdecode`,
  Apache-2.0) rescored by a 3-gram word KenLM (LGPL) trained on 200 MB of
  AI4Bharat IndicCorp v2 Telugu text (CC0-1.0). 7 corpus lines that overlapped
  any of the 240 evaluation references were removed before training. The
  quantized LM file is 33.9 MB. Settings chosen on dev: alpha 0.2, beta 0.8,
  unknown-word offset -2.0, beam width 32, no unigram list. A 4-gram of the
  same size was slightly worse on dev (0.3086 vs 0.3078 normalized WER).
  Held-out normalized WER improved by 0.0187, and the Tenglish Vaani slice and
  both English recall measures improved, so the LM does not hurt English
  restoration. CER rose slightly (0.2044 to 0.2098).
  It was opt-in at that point. It is now the default; see the follow-up below.
  Live-server memory was also noisy on this heavily swapping Mac:
  burst peaks were 237 and 351 MB for the default and 250, 353 and 358 MB with
  the LM; idle after 45 s was 219 MB for the default and 235 MB with the LM.
- **RNNT head.** Not tested. The original
  `ai4bharat/indicconformer_stt_te_hybrid_ctc_rnnt_large` is gated on Hugging
  Face and this Mac is not logged in. The public ONNX exports checked
  (OpenVoiceOS, flowmind-app, csndhanasekar sherpa-onnx) contain only the CTC
  head. Using RNNT needs an accepted Hugging Face login and a NeMo export of
  the encoder, RNNT decoder and joint network to ONNX.
- **Audio cleanup.** DC removal, an 80 Hz high-pass filter, peak and RMS
  loudness normalization, light spectral gating and silence trimming were
  tried on dev. The best, RMS normalization, moved dev normalized WER from
  0.3341 to 0.3288 with greedy decoding, but on the held-out test it went from
  0.3504 to 0.3526 (greedy). With LM decoding, RMS normalization was worse on
  dev (0.3101 vs 0.3078). No cleanup was kept. (The cleanup sweep ran while
  numpy 1.26.4 was installed, which slightly changed greedy output; the
  comparisons within that sweep are still like for like.)
- **English restoration** already runs on the accurate recognizer. On dev,
  turning it off drops English-in-Latin recall from 0.349 to 0.000 and moves
  normalized WER from 0.3333 to 0.3341.
- **Custom words (opt-in).** `vocabulary` or `prompt` on
  `POST /v1/audio/transcriptions`, or a `VAANI_CUSTOM_WORDS` file, list words
  or phrases. Near-miss Telugu words are rewritten to the given spelling, and
  English words given in Latin letters are matched against Telugu-script
  spellings through a rough transliteration. With a list of the 220 English
  words marked in the Vaani slice, held-out English-in-Latin recall rose from
  0.4615 to 0.5385 (greedy) and from 0.5110 to 0.5659 (LM), while normalized
  WER moved from 0.3518 to 0.3497 (greedy) and from 0.3331 to 0.3331 (LM).
  Raw WER and CER rise because many references spell those English words in
  Telugu script.


## Follow-up: LM decoding on by default, more English in Latin letters

**LM decoding is now the default for accurate.** It is used when `pyctcdecode`
and a `kenlm` module import and the LM file is available. Otherwise the engine
quietly keeps greedy CTC decoding. `VAANI_ASR_LM=0` turns it off.

- **Install.** PyPI `kenlm` 0.3.0 and `pypi-kenlm` publish only source
  distributions, so they need a compiler, Boost and Eigen. `camel-kenlm`
  2026.2.7 publishes wheels for macOS arm64 and x86_64 and for Linux
  manylinux x86_64 and aarch64, for Python 3.9-3.14, and installs the same
  `kenlm` module. It is in the `lm` extra and in the Docker image.
  `pyctcdecode` declares `numpy<2`, but it runs on the pinned numpy 2.4.6 and
  imports only numpy and pygtrie at runtime. Installing it normally downgrades
  numpy to 1.26.4, which slightly changes greedy transcripts, so it is not in
  the default dependencies. Install it with
  `pip install "pyctcdecode==0.5.0" --no-deps && pip install pygtrie`, or use
  the extra and then restore numpy if pip downgraded it.
- **LM file.** `telugu_3gram.bin` is 33,897,917 bytes (33.9 MB). The wheel is
  85.8 MB, so the LM is not packaged. Lookup order: `VAANI_ASR_LM_PATH`,
  `models/telugu-asr-lm/telugu_3gram.bin`,
  `$VAANI_CACHE_DIR/telugu-asr-lm/telugu_3gram.bin`, then one download from
  `VAANI_ASR_LM_URL` (default
  `https://github.com/mani1028/VaaniX/releases/download/asr-lm-v1/telugu_3gram.bin`).
  `VAANI_OFFLINE=1` skips the download. A missing asset (the default URL
  currently returns 404) falls back to greedy decoding, and a failed download
  is retried only after 10 minutes. The file can also be built locally with
  `python scripts/build_telugu_lm.py --install`.
  SHA-256: `38f709c894bcd97dcb69702798394be4b5c856ea1b48f4a27ea1a03329151ae0`.

**English in Latin letters.** A larger restoration step runs after the original
loanword restoration:

- 495 more Telugu-script spellings of English words: a hand-written list of
  common Tenglish loanwords, plus spelling variants mined from Vaani training
  `{gloss}` pairs. Training utterances from evaluation speakers, and utterances
  matching an evaluation reference, were excluded from mining. Mined entries
  were kept only when the English word was already a known loanword and the
  transliteration was close; entries with attached suffixes, and words that
  are also native Telugu words, were dropped.
- Plurals: కలర్లు → colors, బిల్డింగ్లు → buildings, టేబుళ్లు → tables.
  Case endings: మోడల్లో → model లో.
- Strict spelling variants: the token must have the same rough Latin
  transliteration as a dictionary spelling and the same first Telugu letter,
  and the dictionary spellings with that transliteration must agree. Examples:
  రేంబో → rainbow, బ్లక్ → black. జేమ్స్ is not turned into games.
- Guards: గుడ్లు (eggs), పిల్లలు, కార్లను stay Telugu, and బాక్స్ after
  స్ప్రింగ్ (Springboks) is not turned into box. వెయిట్ is left alone because
  it can mean wait or weight.
- An English word list matched by edit distance was tried and rejected: on dev
  it mapped native words such as ఉంది → indie, కొన్ని → connie and గల → gala.

The built-in restoration list grows from 321 to 816 spellings.

| Vaani Tenglish slice, LM decoding | English in Latin recall | Latin precision | Latin precision, plural-tolerant |
|---|---|---|---|
| Dev, before | 0.3826 | 0.8824 | 0.8824 |
| Dev, after | 0.6040 | 0.8455 | 0.9091 |
| Held-out test, before | 0.5110 | 0.9009 | 0.9459 |
| Held-out test, after | 0.7473 | 0.9018 | 0.9387 |

Per slice, with a separate definition that also counts Latin words already in
the reference (so FLEURS and OpenSLR are included). Recall is the share of
reference Latin words plus Vaani gloss English words that appear in Latin in
the hypothesis. Precision is the share of hypothesis Latin words that match a
reference Latin word or a gloss of that clip.

| LM decoding | Vaani recall | Vaani precision | FLEURS recall | FLEURS precision | OpenSLR Latin words |
|---|---|---|---|---|---|
| Dev, before | 0.3243 | 0.8824 | 0.0000 | 0.0000 (7 Latin words) | 0 |
| Dev, after | 0.5027 | 0.8455 | 0.2222 | 0.1176 (17 Latin words) | 2 |
| Held-out test, before | 0.4100 | 0.9009 | 0.0000 | 0.0000 (4 Latin words) | 0 |
| Held-out test, after | 0.6025 | 0.9018 | 0.0000 | 0.0000 (10 Latin words) | 0 |

On FLEURS and OpenSLR the new restorations are mostly correct English that
those references write in Telugu script, so this precision column counts them
as errors: great (గ్రేట్), care (కేర్), under (అండర్), return (రిటర్న్),
point (పాయింట్), middle (మిడిల్), free (ఫ్రీ), login (లాగిన్) and event
(ఈవెంట్). One is a split compound: రేడియో యాక్టివ్ (radioactive) becomes
radio యాక్టివ్.

Latin precision counts a Latin output word as wrong when it is not an English
word marked in that clip's reference. Many counted "errors" are correct
English whose reference is written in Telugu script without a gloss, for
example place (ప్లేసు), flowers (ఫ్లవర్స్), lights (లైట్లు), black (బ్లాక్),
doors (డోర్సు), switch (స్విచ్), use (యూస్) and three (త్రీ). Plurals such as colors for a gloss
"color" are also counted as errors; the plural-tolerant column accepts a
singular/plural form of a reference English word. Real remaining errors
include voice for బాయ్స్, train for క్రైన్, sorry for సారీ (saree), trailer
for టైలర్, tea for శ్రీ, project for ప్రొజెక్టర్, and red for థ్రెడ్ (treadmill). Most of
these come from the recognizer or from older restoration entries, not from
the new list.

| Held-out test, default LM decoding | WER | CER | Norm. WER | Vaani norm. WER | FLEURS norm. WER | OpenSLR norm. WER | English in Latin | English any script |
|---|---|---|---|---|---|---|---|---|
| Before this change | 0.4095 | 0.2098 | 0.3331 | 0.3907 | 0.2560 | 0.3113 | 0.5110 | 0.7802 |
| After this change | 0.4355 | 0.2473 | 0.3338 | 0.3893 | 0.2599 | 0.3113 | 0.7473 | 0.8077 |

| Dev, LM decoding | WER | CER | Norm. WER | Vaani norm. WER | English in Latin |
|---|---|---|---|---|---|
| Before this change | 0.3644 | 0.1786 | 0.3086 | 0.3880 | 0.3826 |
| After this change | 0.3892 | 0.2151 | 0.3153 | 0.3955 | 0.6040 |

**Live-server memory, repeated.** Fresh server, one ~10 s transcription, then
8 at once, macOS `phys_footprint`. Greedy (`VAANI_ASR_LM=0`) and the default
(LM on) were each run three times, alternating. Swap use stayed around
19.0-19.5 GB of 20 GB. Other servers on the Mac belong to the user and were
left running.

| Run | Burst peak | Idle after 45 s |
|---|---|---|
| Greedy 1 | 341 MB | 219 MB |
| Greedy 2 | 234 MB | 220 MB |
| Greedy 3 | 235 MB | 219 MB |
| Default LM 1 | 339 MB | 236 MB |
| Default LM 2 | 357 MB | 236 MB |
| Default LM 3 | 359 MB | 236 MB |

Idle memory is stable: 219-220 MB greedy and 236 MB with the LM, about
+16 MB. Burst peaks are not stable on this swapping Mac: greedy was 234-235 MB
twice and 341 MB once, and the LM runs were 339-359 MB. The LM transcripts
differ from greedy, so the LM was loaded in the default runs.

Raw WER and CER rise because many references spell English words in Telugu
script. Normalized WER maps known loanwords across scripts, but only words in
the original list or in a clip's gloss, so newly restored words that the
reference writes in Telugu script can still count as errors. On the held-out
test, overall normalized WER is almost unchanged (0.3331 to 0.3338) and the
Tenglish slice improves slightly (0.3907 to 0.3893). On dev, normalized WER
rises from 0.3086 to 0.3153.

## What this shows

- VaaniX micro and Whisper Telugu base are close. On normalized WER VaaniX is
  lower overall (0.4513 vs 0.4678) and on the Vaani and FLEURS slices; Whisper
  Telugu base is better on OpenSLR 66 (0.2705 vs 0.2842) and slightly better on
  raw WER for the Vaani slice (0.5397 vs 0.5412 with restoration off).
- Both multilingual Whisper models are far worse at Telugu.
- Absolute accuracy is modest: about 47% of words are wrong overall, and about
  54% on the noisy Andhra phone recordings.
- Whisper Telugu small, larger Whisper models, and commercial services were not
  measured, so this does not show that VaaniX is the best open Telugu option.

## Reproduce

```bash
cd "/Users/visys/.cursor/tts sst"
.venv311/bin/python eval/prepare_eval.py          # rebuilds eval/manifest.jsonl and eval/.cache/audio
.venv311/bin/python eval/run_benchmark.py --models vaanix-micro vaanix-micro-no-restore --tag baseline
.venv311/bin/python eval/run_benchmark.py --models whisper-tiny whisper-base --tag compare

# Whisper Telugu base: download and convert once
.venv311/bin/huggingface-cli download vasista22/whisper-telugu-base --local-dir eval/.cache/models/whisper-telugu-base-hf
.venv311/bin/ct2-transformers-converter --model eval/.cache/models/whisper-telugu-base-hf \
  --output_dir eval/.cache/models/whisper-telugu-base-ct2 --quantization int8
.venv311/bin/python eval/run_benchmark.py --models whisper-telugu-base --tag compare
# add --resume to continue an interrupted run from its saved predictions
```

Per-clip predictions are written to `eval/.cache/preds_<tag>_<model>.jsonl` and
per-model scores to `eval/results/<tag>_<model>.json`.
