"""Build the voice pack release asset: dist-voices/vaanix-voice-te.tar.gz + .sha256.

Run from the repo root:  python scripts/build_voice_pack.py
The archive holds one folder, vaanix-voice-te/, with every file the speech
engine needs, including onnx/base (used when no speaker is named).
"""
from __future__ import annotations

import gzip
import hashlib
import io
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "lite" / "models" / "vaanix-voice-te"
OUT = ROOT / "dist-voices"
NAME = "vaanix-voice-te"


def main() -> None:
    files = sorted(
        p for p in PACK.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc" and p.name != ".DS_Store"
    )
    for p in files:
        with p.open("rb") as fh:
            if fh.read(80).startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise SystemExit(f"{p} is a Git LFS pointer; run git lfs pull first")
    OUT.mkdir(exist_ok=True)
    target = OUT / f"{NAME}.tar.gz"
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for p in files:
            info = tar.gettarinfo(str(p), arcname=f"{NAME}/{p.relative_to(PACK).as_posix()}")
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mtime = 0
            with p.open("rb") as fh:
                tar.addfile(info, fh)
    with target.open("wb") as fh, gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0, compresslevel=9) as gz:
        gz.write(raw.getvalue())
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    (OUT / f"{NAME}.tar.gz.sha256").write_text(f"{digest}  {NAME}.tar.gz\n")
    print(f"{target} {target.stat().st_size} bytes")
    print(f"sha256 {digest}")
    for p in files:
        print(f"  {p.stat().st_size:>10}  {p.relative_to(PACK)}")


if __name__ == "__main__":
    main()
