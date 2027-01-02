"""Live-server memory test: fresh server, idle, one ~10 s transcription, 8-parallel burst, idle after sweeper.
usage: live_server.py <label> [ENV=VAL ...]
"""
import json, os, re, subprocess, sys, time, threading
from pathlib import Path
import httpx
ROOT = Path(__file__).resolve().parents[2]
PORT = 18095
label = sys.argv[1]
env = dict(os.environ)
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1); env[k] = v
env.pop("MallocLargeCache", None)  # telugu-api sets it itself
clip = ROOT / "eval/.cache/audio/fleurs_te_test/fleurs_044.wav"

def fp(pid):
    try:
        out = subprocess.check_output(["footprint", "-p", str(pid)], stderr=subprocess.DEVNULL, text=True, timeout=10)
    except Exception:
        return None, None
    def g(key):
        m = re.search(key + r":\s*([0-9.]+)\s*([KMG]B)", out)
        if not m: return None
        v = float(m.group(1)); u = m.group(2)
        return round(v / 1024 if u == "KB" else v * 1024 if u == "GB" else v, 1)
    return g("phys_footprint"), g("phys_footprint_peak")

log = open(ROOT / f"eval/asr_opt/live_{label}.log", "w")
proc = subprocess.Popen([str(ROOT / ".venv311/bin/telugu-api")], cwd=str(ROOT), env={**env, "VAANI_PORT": str(PORT), "TELUGU_PORT": str(PORT)}, stdout=log, stderr=subprocess.STDOUT)
pid = proc.pid
base = f"http://127.0.0.1:{PORT}"
try:
    for _ in range(120):
        try:
            httpx.get(base + "/api/v1/health", timeout=2); break
        except Exception:
            time.sleep(0.5)
    time.sleep(2)
    res = {"label": label, "env": sys.argv[2:]}
    res["idle_before"] = fp(pid)[0]
    data = clip.read_bytes()
    model = env.get("LIVE_MODEL")
    def post():
        files = {"file": ("clip.wav", data, "audio/wav")}
        form = {"model": model} if model else {}
        r = httpx.post(base + "/v1/audio/transcriptions", files=files, data=form, timeout=300)
        return r.status_code, r.json().get("text", "")[:60] if r.headers.get("content-type","").startswith("application/json") else r.text[:60]
    t0 = time.perf_counter()
    st, txt = post()
    res["one_status"] = st; res["one_text"] = txt; res["one_s"] = round(time.perf_counter() - t0, 2)
    time.sleep(1)
    res["after_one"] = fp(pid)[0]
    peak = [0.0]; stop = threading.Event()
    def sampler():
        while not stop.is_set():
            c, p = fp(pid)
            if c and c > peak[0]: peak[0] = c
            time.sleep(0.1)
    th = threading.Thread(target=sampler); th.start()
    results = [None] * 8
    def worker(i):
        results[i] = post()
    t0 = time.perf_counter()
    ths = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    [t.start() for t in ths]; [t.join() for t in ths]
    res["burst_s"] = round(time.perf_counter() - t0, 2)
    time.sleep(0.5)
    stop.set(); th.join()
    res["burst_statuses"] = [r[0] for r in results]
    res["burst_peak_sampled"] = peak[0]
    res["burst_peak_proc"] = fp(pid)[1]
    res["after_burst"] = fp(pid)[0]
    time.sleep(30)
    res["idle_after_30s"] = fp(pid)[0]
    time.sleep(15)
    res["idle_after_45s"] = fp(pid)[0]
    print(json.dumps(res, ensure_ascii=False))
finally:
    proc.terminate()
    try: proc.wait(10)
    except Exception: proc.kill()
