"""Mine Telugu-script spellings of English words from Vaani {gloss} annotations.

Only utterances from speakers that are NOT in the 240-clip evaluation set are
used, and utterances whose text matches an evaluation reference are dropped.
"""
import json, re, sys, pyarrow.parquet as pq
from pathlib import Path
from collections import Counter, defaultdict

rows = [json.loads(l) for l in open("eval/manifest.jsonl")]
eval_spk = {r["speaker_id"] for r in rows if r["slice"].startswith("vaani")}
eval_src = {r["source_id"] for r in rows if r["slice"].startswith("vaani")}

def norm(t):
    return " ".join(re.sub(r"[^\u0C00-\u0C7F ]", " ", t or "").split())

eval_txt = set()
for r in rows:
    eval_txt.add(norm(r["reference"])); eval_txt.add(norm(r.get("reference_raw")))

t = pq.read_table("data/raw/research/vaani-andhra/audio/train-00000-of-00001.parquet",
                  columns=["file_name", "transcript", "speakerID"]).to_pylist()
SUFFIXES = {"లో", "కి", "కు", "తో", "గా", "ని", "ను", "లు", "పై", "పైన", "నుంచి", "నుండి", "ల", "ది", "ద", "యొక్క", "లా", "లాగా"}
pairs = Counter()
kept = 0
for x in t:
    if x["speakerID"] in eval_spk or x["file_name"] in eval_src:
        continue
    tr = x["transcript"] or ""
    if norm(tr) in eval_txt:
        continue
    kept += 1
    toks = tr.split()
    for i, tok in enumerate(toks):
        if not tok.startswith("{"):
            continue
        # gather the full {...} which may contain spaces
        j = i
        buf = tok
        while not buf.endswith("}") and j + 1 < len(toks):
            j += 1
            buf += " " + toks[j]
        en = buf.strip("{}").strip().lower()
        k = i - 1
        if k < 0:
            continue
        te = toks[k].strip(".,?!-\"'")
        if te in SUFFIXES and k - 1 >= 0:
            te = toks[k - 1].strip(".,?!-\"'") + te
        if not te or te.startswith("<") or te.startswith("["):
            continue
        pairs[(te, en)] += 1

print("kept utterances", kept, "pair tokens", sum(pairs.values()), "distinct", len(pairs))
_OUT = Path("eval/.cache/english/mined_pairs.json")
_OUT.parent.mkdir(parents=True, exist_ok=True)
with _OUT.open("w", encoding="utf-8") as _handle:
    json.dump([[a, b, c] for (a, b), c in pairs.most_common()], _handle, ensure_ascii=False)
print("wrote", _OUT)
by = defaultdict(Counter)
for (te, en), c in pairs.items():
    by[te][en] += c
print("distinct te", len(by))
for te in ["లో", "కి", "వాల్ కి", "వాల్", "రూములో", "టబ్బులో"]:
    if te in by: print(te, dict(by[te]))
