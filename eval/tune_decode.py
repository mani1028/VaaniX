#!/usr/bin/env python3
"""Fast, disciplined FasterWhisper decoding sweep on dev manifest."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from faster_whisper import WhisperModel
from eval.run_benchmark import score_predictions, script_normalize
from telugu_speech.asr.decode import DecodingConfig, word_quality
from telugu_speech.asr.infer import _collapse_repeated_phrase, _segment_kept
from telugu_speech.asr.utf8_repair import repair_segments
from telugu_speech.evaluation.asr_metrics import edit_counts
from telugu_speech.text.normalization import tokens
from telugu_speech.text.postprocess import clean_transcript


def add_sdi(manifest: list[dict], preds: dict[str, dict], scores: dict) -> dict:
    S = D = I = N = 0
    for r in manifest:
        ref = script_normalize(r["reference"], r.get("gloss_pairs", []))
        hyp = script_normalize(preds[r["id"]]["hypothesis"], r.get("gloss_pairs", []))
        rt, ht = tokens(ref), tokens(hyp)
        ec = edit_counts(rt, ht)
        S += ec.substitutions; D += ec.deletions; I += ec.insertions; N += len(rt)
    scores["overall"]["S_rate"] = round(S / max(1, N), 4)
    scores["overall"]["D_rate"] = round(D / max(1, N), 4)
    scores["overall"]["I_rate"] = round(I / max(1, N), 4)
    return scores


def print_row(name: str, scores: dict, wall: float) -> None:
    o = scores["overall"]
    v = scores.get("vaani_andhra_codemix", {})
    fl = scores.get("fleurs_te_test", {})
    oslr = scores.get("openslr66_te", {})
    print(
        f"{name:22s} normWER={o['norm_wer']:.4f} WER={o['wer']:.4f} CER={o['cer']:.4f} "
        f"(S={o['S_rate']:.3f} D={o['D_rate']:.3f} I={o['I_rate']:.3f}) "
        f"vaani={v.get('norm_wer',0):.4f} fleurs={fl.get('norm_wer',0):.4f} oslr={oslr.get('norm_wer',0):.4f} "
        f"RTF={o['rtf']:.3f} wall={wall:.1f}s",
        flush=True,
    )


def score_raw_segments(manifest: list[dict], raw_by_id: dict[str, tuple[list, float]], wpt: float, filter_segs: bool) -> dict:
    cfg = DecodingConfig(word_probability_threshold=wpt)
    preds: dict[str, dict] = {}
    for e in manifest:
        segs, dt = raw_by_id[e["id"]]
        kept: list[str] = []
        for seg in segs:
            if filter_segs and not _segment_kept(seg, cfg):
                continue
            words = getattr(seg, "words", None) or []
            if words and wpt > 0.0:
                cwords = []
                for w in words:
                    tok = str(getattr(w, "word", "")).strip()
                    prob = word_quality(w)
                    if not tok:
                        continue
                    if prob is not None and prob < wpt:
                        continue
                    cwords.append(tok)
                if not cwords:
                    continue
                txt = _collapse_repeated_phrase(" ".join(cwords))
            else:
                txt = _collapse_repeated_phrase(str(getattr(seg, "text", "")).strip())
            if txt:
                kept.append(txt)
        hyp = clean_transcript("\n".join(kept), restore_english=True)
        preds[e["id"]] = {"id": e["id"], "hypothesis": hyp, "elapsed_s": round(dt, 4)}
    return add_sdi(manifest, preds, score_predictions(manifest, preds))


def run_config(model: WhisperModel, manifest: list[dict], overrides: dict) -> dict:
    base = DecodingConfig()
    beam_size = overrides.get("beam_size", base.beam_size)
    best_of = overrides.get("best_of", 5)
    temperature = overrides.get("temperature", base.temperature)
    vad_enabled = overrides.get("vad_enabled", base.vad_enabled)
    vad_params = {
        "threshold": overrides.get("vad_threshold", base.vad_threshold),
        "min_speech_duration_ms": overrides.get("vad_min_speech_duration_ms", base.vad_min_speech_duration_ms),
        "min_silence_duration_ms": overrides.get("vad_min_silence_duration_ms", base.vad_min_silence_duration_ms),
        "speech_pad_ms": overrides.get("vad_speech_pad_ms", base.vad_speech_pad_ms),
    }
    cond_prev = overrides.get("condition_on_previous_text", base.condition_on_previous_text)
    logprob_thresh = overrides.get("logprob_threshold", base.logprob_threshold)
    no_speech_thresh = overrides.get("no_speech_threshold", base.no_speech_threshold)
    comp_thresh = overrides.get("compression_ratio_threshold", base.compression_ratio_threshold)
    wpt = overrides.get("word_probability_threshold", 0.0)
    halluc_sil = overrides.get("hallucination_silence_threshold", base.hallucination_silence_threshold)
    word_ts = overrides.get("word_timestamps", False)
    rep_pen = overrides.get("repetition_penalty", 1.0)
    no_rep = overrides.get("no_repeat_ngram_size", 0)
    len_pen = overrides.get("length_penalty", 1.0)
    initial_prompt = overrides.get("initial_prompt", None)
    hotwords = overrides.get("hotwords", None)
    filter_segs = overrides.get("filter_segments", True)

    cfg_filter = DecodingConfig(
        beam_size=beam_size,
        temperature=temperature[0] if isinstance(temperature, (tuple, list)) else temperature,
        vad_enabled=vad_enabled,
        vad_threshold=vad_params["threshold"],
        vad_min_speech_duration_ms=vad_params["min_speech_duration_ms"],
        vad_min_silence_duration_ms=vad_params["min_silence_duration_ms"],
        vad_speech_pad_ms=vad_params["speech_pad_ms"],
        no_speech_threshold=no_speech_thresh,
        logprob_threshold=logprob_thresh,
        compression_ratio_threshold=comp_thresh,
        word_probability_threshold=wpt,
        hallucination_silence_threshold=halluc_sil,
        condition_on_previous_text=cond_prev,
    )

    preds: dict[str, dict] = {}
    for e in manifest:
        wav = REPO_ROOT / e["audio"]
        t0 = time.perf_counter()
        kwargs = dict(
            language="te",
            beam_size=beam_size,
            best_of=best_of,
            temperature=temperature,
            vad_filter=vad_enabled,
            vad_parameters=vad_params if vad_enabled else None,
            condition_on_previous_text=cond_prev,
            log_prob_threshold=logprob_thresh,
            no_speech_threshold=no_speech_thresh,
            compression_ratio_threshold=comp_thresh,
            word_timestamps=word_ts,
            hallucination_silence_threshold=halluc_sil if word_ts else None,
            repetition_penalty=rep_pen,
            no_repeat_ngram_size=no_rep,
            length_penalty=len_pen,
        )
        if initial_prompt is not None:
            kwargs["initial_prompt"] = initial_prompt
        if hotwords is not None:
            kwargs["hotwords"] = hotwords
        segs, _ = model.transcribe(str(wav), **kwargs)
        segs = repair_segments(list(segs), model)
        kept: list[str] = []
        for seg in segs:
            if filter_segs and not _segment_kept(seg, cfg_filter):
                continue
            words = getattr(seg, "words", None) or []
            if word_ts and words and wpt > 0.0:
                cwords = [str(getattr(w, "word", "")).strip() for w in words if str(getattr(w, "word", "")).strip() and (word_quality(w) is None or word_quality(w) >= wpt)]
                if not cwords:
                    continue
                txt = _collapse_repeated_phrase(" ".join(cwords))
            else:
                txt = _collapse_repeated_phrase(str(getattr(seg, "text", "")).strip())
            if txt:
                kept.append(txt)
        hyp = clean_transcript("\n".join(kept), restore_english=True)
        dt = time.perf_counter() - t0
        preds[e["id"]] = {"id": e["id"], "hypothesis": hyp, "elapsed_s": round(dt, 4)}
    return add_sdi(manifest, preds, score_predictions(manifest, preds))


FAST_CONFIGS: list[tuple[str, dict]] = [
    ("nowts_beam5", {"word_timestamps": False}),
    ("nowts_beam1", {"word_timestamps": False, "beam_size": 1}),
    ("nowts_beam3", {"word_timestamps": False, "beam_size": 3}),
    ("nowts_vad_off", {"word_timestamps": False, "vad_enabled": False}),
    ("nowts_vad_loose", {"word_timestamps": False, "vad_threshold": 0.3, "vad_min_speech_duration_ms": 150, "vad_min_silence_duration_ms": 600, "vad_speech_pad_ms": 300}),
    ("nowts_temp_fb", {"word_timestamps": False, "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)}),
    ("nowts_cond_prev", {"word_timestamps": False, "condition_on_previous_text": True}),
    ("nowts_rep_1.05", {"word_timestamps": False, "repetition_penalty": 1.05}),
    ("nowts_rep_1.10", {"word_timestamps": False, "repetition_penalty": 1.10}),
    ("nowts_norep_3", {"word_timestamps": False, "no_repeat_ngram_size": 3}),
    ("nowts_len_1.2", {"word_timestamps": False, "length_penalty": 1.2}),
    ("nowts_prompt", {"word_timestamps": False, "initial_prompt": "ఇది తెలుగు మరియు English కలిసిన సంభాషణ. phone, mobile, number, time, school, hospital, road, bus, shop, work, office, bank, call, check."}),
    ("nowts_hotwords", {"word_timestamps": False, "hotwords": "phone mobile number time school hospital road bus shop work office police bank video call email password update download check"}),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=REPO_ROOT / "eval/manifest_dev.jsonl")
    ap.add_argument("--model", default=str(REPO_ROOT / "models/telugu-asr-micro"))
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "eval/results/decode_sweep_dev.jsonl")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--configs-json", type=Path, default=None)
    ap.add_argument("--skip-wpt", action="store_true")
    args = ap.parse_args()

    manifest = [json.loads(l) for l in args.manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    model = WhisperModel(args.model, device="cpu", compute_type="int8", cpu_threads=args.threads, num_workers=1, local_files_only=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    with open(args.out, "w", encoding="utf-8") as f:
        if not args.skip_wpt and not args.configs_json:
            # One word_timestamps=True pass to test wpt thresholds offline
            base = DecodingConfig()
            raw_by_id: dict[str, tuple[list, float]] = {}
            t_all = time.perf_counter()
            for e in manifest:
                wav = REPO_ROOT / e["audio"]
                t0 = time.perf_counter()
                segs, _ = model.transcribe(
                    str(wav),
                    language="te",
                    beam_size=base.beam_size,
                    temperature=base.temperature,
                    vad_filter=base.vad_enabled,
                    vad_parameters={
                        "threshold": base.vad_threshold,
                        "min_speech_duration_ms": base.vad_min_speech_duration_ms,
                        "min_silence_duration_ms": base.vad_min_silence_duration_ms,
                        "speech_pad_ms": base.vad_speech_pad_ms,
                    },
                    condition_on_previous_text=base.condition_on_previous_text,
                    log_prob_threshold=base.logprob_threshold,
                    no_speech_threshold=base.no_speech_threshold,
                    compression_ratio_threshold=base.compression_ratio_threshold,
                    word_timestamps=True,
                    hallucination_silence_threshold=base.hallucination_silence_threshold,
                )
                segs = repair_segments(list(segs), model)
                raw_by_id[e["id"]] = (segs, time.perf_counter() - t0)
            wall = round(time.perf_counter() - t_all, 1)
            for name, wpt, fseg in [
                ("baseline_wpt0.6", 0.6, True),
                ("wts_wpt0.4", 0.4, True),
                ("wts_wpt0.3", 0.3, True),
                ("wts_wpt0.2", 0.2, True),
                ("wts_wpt0.0", 0.0, True),
                ("wts_wpt0.0_nofilt", 0.0, False),
            ]:
                sc = score_raw_segments(manifest, raw_by_id, wpt, fseg)
                row = {"name": name, "overrides": {"word_timestamps": True, "word_probability_threshold": wpt, "filter_segments": fseg}, "wall_s": wall, "scores": sc}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print_row(name, sc, wall)

        configs = FAST_CONFIGS
        if args.configs_json:
            raw = json.loads(args.configs_json.read_text(encoding="utf-8"))
            configs = [(item["name"], item["overrides"]) for item in raw]

        for name, ov in configs:
            t0 = time.perf_counter()
            sc = run_config(model, manifest, ov)
            wall = round(time.perf_counter() - t0, 1)
            row = {"name": name, "overrides": ov, "wall_s": wall, "scores": sc}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print_row(name, sc, wall)


if __name__ == "__main__":
    main()
