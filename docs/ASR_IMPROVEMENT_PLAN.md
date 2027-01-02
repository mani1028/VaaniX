# VaaniX Telugu & Tenglish ASR Improvement Plan

**Recommended path: fine-tune the accurate engine** (AI4Bharat IndicConformer Telugu, the model behind VaaniX accurate mode) with [`eval/finetune/vaanix_indicconformer_finetune.ipynb`](../eval/finetune/vaanix_indicconformer_finetune.ipynb).

**Option: fine-tune the small default model** (Whisper Telugu tiny, `models/telugu-asr-micro`) with [`eval/finetune/vaanix_small_model_finetune_kaggle.ipynb`](../eval/finetune/vaanix_small_model_finetune_kaggle.ipynb). Use this only if the small model's low memory matters more than accuracy.

Both notebooks run for **free** on **Kaggle** (~30 GPU hours/week on T4 or P100, up to 12 hours per session) or **Google Colab** (free T4, shorter sessions), and both save checkpoints so a run can span several sessions.

---

## 0. Where accuracy stands today

Held-out test set `eval/manifest_test.jsonl` (120 clips: 60 noisy Andhra Pradesh phone recordings from Vaani, many with English mixed in; 30 FLEURS te_in; 30 OpenSLR 66). Scores are normalized WER, where an English word counts as correct in either English or Telugu script.

| Engine | Held-out normalized WER | Peak memory |
|---|---|---|
| Accurate mode (IndicConformer Telugu, ONNX int8) | **0.3518** | ~630 MB |
| Whisper Telugu small | ~0.37 | ~830 MB |
| Default small model (Whisper Telugu tiny) | ~0.47 | ~420 MB |

The accurate engine is the better starting point: it is already the most accurate, and a 120M-parameter Conformer has more room to adapt than the 39M-parameter tiny model.

---

## 1. Recommended: fine-tune IndicConformer Telugu

### Starting checkpoint

- `ai4bharat/indicconformer_stt_te_hybrid_ctc_rnnt_large` on Hugging Face: MIT licence, **gated** (automatic approval after accepting the terms, so a Hugging Face read token is required). File: `indicconformer_stt_te_hybrid_rnnt_large.nemo`.
- 120M-parameter Conformer encoder, hybrid CTC/RNNT. VaaniX decodes the **CTC** head, and the notebook trains that head.
- The model card asks for AI4Bharat's NeMo fork, branch `nemo-v2` (version 1.23.0rc0). The notebook installs it, pinned with PyTorch Lightning 2.2.5, and falls back to upstream `nemo_toolkit[asr]==1.23.0`.
- VaaniX runs the ONNX export `OpenVoiceOS/ai4bharat-indicconformer-te-onnx` (MIT, not gated): `model.int8.onnx`, `vocab.txt`, `config.json`. The notebook writes the same three files with the same input/output names (`audio_signal`, `length` -> `logprobs`, 257 outputs).

### English words and the vocabulary

The shipped `vocab.txt` has 256 SentencePiece tokens plus `<blk>`, and **none of the tokens contain Latin letters**. The model can only write English words in Telugu script. So the notebook:

- removes Vaani `{english}` glosses and keeps the Telugu-script word in front of them (`జాబ్స్ {jobs}` -> `జాబ్స్`);
- drops clips that still contain Latin letters after cleaning;
- leaves English restoration to VaaniX's postprocessing, which converts common English words written in Telugu script back to Latin script.

This differs from the small-model notebook, whose Whisper tokenizer can emit Latin letters.

### Training data

Only openly licensed data, with every speaker and clip ID from `eval/manifest_dev.jsonl` and `eval/manifest_test.jsonl` excluded (the lists are embedded in the notebook).

| Dataset | Hugging Face ID | Gated | Licence | Telugu size on HF | Default cap in notebook |
|---|---|---|---|---|---|
| IISc Vaani, Telugu | `ARTPARK-IISc/Vaani`, config `audio/Telugu` | yes (auto) | CC-BY-4.0 | 1,497,049 rows, but only rows with `isTranscriptionAvailable = Yes` have transcripts; transcribed Telugu hours not verified | 12 h |
| Vaani Andhra Pradesh sample | `SujithPulikodan/Vaani-sample-data` | no | CC-BY-4.0 (inherits from Vaani) | 1,302 clips, ~1.9 h | 2 h |
| AI4Bharat IndicVoices, Telugu | `ai4bharat/IndicVoices`, `telugu` | yes (auto) | CC-BY-4.0 | 269,306 train clips; hours not verified | 10 h |
| AI4Bharat Kathbath, Telugu | `ai4bharat/Kathbath`, `telugu` | yes (auto) | CC-BY-4.0 on HF (card text also says the packaging is CC0) | 70,673 train clips; hours not verified | 6 h |
| Google FLEURS te_in | `google/fleurs`, `te_in` | no | CC-BY-4.0 | train 2,302 clips, ~7.9 h (validation adds a little) | 8 h |
| OpenSLR 66 | `deboleen6/telugu_OpenSLR` | no | CC-BY-SA-4.0 (ShareAlike) | ~4-5 h | off (0 h) |
| AI4Bharat Shrutilipi, Telugu | `ai4bharat/Shrutilipi`, `telugu` | yes (auto) | CC-BY-4.0 | 56,082 train clips, weakly aligned broadcast news; not used by default | not used |

The caps add up to about 38 hours before the duration filter. Audio is streamed, resampled to 16 kHz, and clipped to 0.6-20 s. Half of the training clips get light augmentation: phone band-pass (300-3400 Hz), added noise at 5-20 dB SNR, or a small speed change.

### Recipe

- fp16 mixed precision (T4 and P100 have no bf16), gradient clipping 1.0, duration-bucketed batches of about 160 s of audio, accumulation 2.
- **Stage 1:** encoder frozen, decoder heads trained for 600 steps, learning rate 1e-4.
- **Stage 2:** encoder unfrozen, up to 3 epochs, learning rate 2e-5 with warmup and cosine decay.
- Validation WER/CER on a held-out slice of the training data at every epoch; the best checkpoint by validation WER is exported.
- Checkpoints every 250 steps and at the end of training, saved to `/kaggle/working/vaanix_indicconformer` or Google Drive `MyDrive/vaanix_indicconformer`. Re-running the training cell resumes from the latest checkpoint of the current stage. Each session stops itself after 8.5 hours.
- Export: CTC head to ONNX, dynamic int8 quantization with ONNX Runtime, `vocab.txt` and `config.json`, a sanity transcription using VaaniX's own numpy features, and a zip.

### Expected GPU time

Estimate, not measured: roughly **6-12 T4 hours** for the default ~35 hours of audio (data download and preparation 1-2 h, stage 1 under 1 h, 3 epochs of stage 2 about 4-8 h, export under 0.5 h). That fits in Kaggle's weekly quota over 1-3 sessions; Colab free sessions are shorter, so expect more sessions there.

### Putting the result into VaaniX

1. Unzip `vaanix-accurate-finetuned.zip` into `models/telugu-asr-accurate-finetuned/`.
2. Run the server in accurate mode with `VAANI_ASR_MODEL=accurate` and `VAANI_ASR_ACCURATE_DIR` pointing at that folder. `resolve_accurate_model_dir()` in `src/telugu_speech/asr/indicconformer_onnx.py` reads this variable and skips the download when the folder already has `model.int8.onnx` and `vocab.txt`.
3. `eval/bench_accurate.py` ignores that variable and always loads `eval/.cache/models/indicconformer-te-onnx-int8`. Back that folder up, copy the new files in, then run:
   ```bash
   .venv311/bin/python eval/bench_accurate.py --model indicconformer-te-onnx-int8 --manifest eval/manifest_test.jsonl --tag finetuned_test120
   ```
4. Keep the new model only if held-out normalized WER improves, especially on `vaani_andhra_codemix`, without hurting `fleurs_te_test` or `openslr66_te`.

---

## 2. Honest expectations

No WER is promised, and nothing has been trained yet.

- **Clean read speech** (FLEURS) is already the easier slice. A small gain is plausible; a large one is not, because the model was already trained on this kind of audio.
- **Noisy phone audio with English mixed in** (the Vaani Andhra slice) is where fine-tuning can help most, because the training mix leans toward that domain. It is also the hardest slice. Even a good result would likely leave a large share of words wrong there; getting this slice near 20% wrong is not realistic from one free-GPU fine-tune.
- Fine-tuning can also make things worse (forgetting clean speech, or int8 export changing outputs). That is why the decision rests on `eval/manifest_test.jsonl`, which is never used for training.
- The notebook's own validation numbers are plain WER on Telugu-script text and are not comparable with VaaniX's normalized WER.

---

## 3. Option: fine-tune the small default model

The small model is `vasista22/whisper-telugu-tiny` (Apache-2.0, 39M parameters), exported as CTranslate2 int8 (~43 MB on disk, ~420 MB peak memory). Its notebook is [`eval/finetune/vaanix_small_model_finetune_kaggle.ipynb`](../eval/finetune/vaanix_small_model_finetune_kaggle.ipynb) (formerly `vaanix_finetune_kaggle.ipynb`).

- It keeps English loanwords in Latin script in the labels, which Whisper can emit.
- fp16, gradient checkpointing, batch 16 x accumulation 2, learning rate 1e-5, checkpoints every 500 steps with auto-resume.
- Output `telugu-asr-micro-finetuned.zip`, dropped into `models/telugu-asr-micro`, scored with `eval/run_benchmark.py --manifest eval/manifest_test.jsonl --models vaanix-micro`.
- Expected room for improvement is smaller than for the accurate engine, because the model is much smaller. Treat any gain as unmeasured until the held-out benchmark is run.
- `vasista22/whisper-telugu-small` can be used as a larger Whisper option by changing `BASE_MODEL`, but it was slightly worse than IndicConformer on the held-out set and uses more memory.

### Small-model data notes

The small-model notebook uses FLEURS te_in train+validation, the Vaani Andhra sample, IndicVoices and Kathbath, with the same exclusion rule for held-out speakers and clips. OpenSLR 66 is CC-BY-SA-4.0; leave it out if the released weights should stay free of ShareAlike terms.
