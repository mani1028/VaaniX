import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
from eval.run_benchmark import score_predictions
man = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
for p in sys.argv[2:]:
    preds = {r["id"]: r for r in (json.loads(l) for l in open(p, encoding="utf-8") if l.strip())}
    s = score_predictions(man, preds)["overall"]
    print(Path(p).name, "WER %.4f CER %.4f normWER %.4f RTF %.4f" % (s["wer"], s["cer"], s["norm_wer"], s["rtf"]))
