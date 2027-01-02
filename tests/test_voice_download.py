"""Voice files download on first use (0.4.0)."""
from __future__ import annotations

import hashlib
import io
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from telugu_speech.asr.infer import ModelUnavailable
from telugu_speech.tts import voices

FILES = {
    "hima_onnx/__init__.py": b"# engine\n",
    "text/normalize.py": b"# normalize\n",
    "text/indic_languages.py": b"# languages\n",
    "tokenizer.model": b"tokenizer",
    "prefix.safetensors": b"prefix",
    "voices/voices.json": b"{}",
    "voices/voices.safetensors": b"presets",
    "onnx/decoder_int8.onnx": b"decoder",
    "onnx/voices/frame_int8.onnx": b"frame",
    "onnx/voices/step_int8.onnx": b"step",
    "onnx/base/frame_int8.onnx": b"base frame",
    "onnx/base/step_int8.onnx": b"base step",
}


def make_archive(path: Path, files=FILES, prefix="vaanix-voice-te") -> str:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(f"{prefix}/{name}" if prefix else name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _Server:
    def __init__(self, directory: Path):
        self.directory = directory
        self.hits = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                outer.hits += 1
                target = outer.directory / Path(self.path).name
                if not target.is_file():
                    self.send_error(404)
                    return
                data = target.read_bytes()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_port}/vaanix-voice-te.tar.gz"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def fresh(tmp_path, monkeypatch):
    """No checkout voices, no bundled voices, empty cache."""
    project = tmp_path / "project"
    project.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    package = tmp_path / "package" / "telugu_speech"
    (package / "tts").mkdir(parents=True)
    served = tmp_path / "served"
    served.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setenv("HOME", str(home))
    for key in ("VAANI_VOICE_DIR", "VAANIX_VOICE_DIR", "VAANI_CACHE_DIR", "VAANI_VOICE_URL",
                "VAANI_VOICE_SHA256", "VAANI_OFFLINE", "VAANIX_NO_VOICE_DOWNLOAD"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(voices, "__file__", str(package / "tts" / "voices.py"))
    archive = served / "vaanix-voice-te.tar.gz"
    digest = make_archive(archive)
    monkeypatch.setattr(voices, "VOICE_PACK_SHA256", digest)
    return project, home, served


def cache_pack(home: Path) -> Path:
    return home / ".cache" / "vaanix" / "vaanix-voice-te"


def test_first_use_downloads_and_second_use_does_not(fresh, monkeypatch):
    _, home, served = fresh
    with _Server(served) as server:
        monkeypatch.setenv("VAANI_VOICE_URL", server.url)
        assert not voices.pack_ready()
        folder = voices.ensure_voice_weights()
        assert folder == cache_pack(home)
        assert (folder / "onnx" / "base" / "step_int8.onnx").read_bytes() == b"base step"
        assert voices.pack_dir() == folder
        assert voices.pack_ready()
        assert voices.ensure_voice_weights() == folder
        assert server.hits == 1
    assert not list(folder.parent.glob(".*download*"))


def test_checksum_mismatch_installs_nothing(fresh, monkeypatch):
    _, home, served = fresh
    monkeypatch.setattr(voices, "VOICE_PACK_SHA256", "0" * 64)
    with _Server(served) as server:
        monkeypatch.setenv("VAANI_VOICE_URL", server.url)
        with pytest.raises(ModelUnavailable, match="checksum"):
            voices.ensure_voice_weights()
    assert not cache_pack(home).exists()
    assert not list(cache_pack(home).parent.glob(".*download-*"))


def test_offline_gives_clear_error(fresh, monkeypatch):
    _, home, served = fresh
    monkeypatch.setenv("VAANI_OFFLINE", "1")
    with _Server(served) as server:
        monkeypatch.setenv("VAANI_VOICE_URL", server.url)
        with pytest.raises(ModelUnavailable, match="VAANI_OFFLINE"):
            voices.ensure_voice_weights()
        assert server.hits == 0
    assert not cache_pack(home).exists()


def test_unreachable_server_gives_clear_error(fresh, monkeypatch):
    monkeypatch.setenv("VAANI_VOICE_URL", "http://127.0.0.1:9/vaanix-voice-te.tar.gz")
    with pytest.raises(ModelUnavailable, match="Could not download the VaaniX voices"):
        voices.ensure_voice_weights()


def test_incomplete_archive_is_rejected(fresh, monkeypatch):
    _, home, served = fresh
    partial = dict(FILES)
    del partial["onnx/voices/step_int8.onnx"]
    digest = make_archive(served / "vaanix-voice-te.tar.gz", partial)
    monkeypatch.setattr(voices, "VOICE_PACK_SHA256", digest)
    with _Server(served) as server:
        monkeypatch.setenv("VAANI_VOICE_URL", server.url)
        with pytest.raises(ModelUnavailable):
            voices.ensure_voice_weights()
    assert not cache_pack(home).exists()


def test_unsafe_archive_path_is_rejected(fresh, monkeypatch):
    _, home, served = fresh
    bad = dict(FILES)
    bad["../../escape.txt"] = b"x"
    digest = make_archive(served / "vaanix-voice-te.tar.gz", bad, prefix="")
    monkeypatch.setattr(voices, "VOICE_PACK_SHA256", digest)
    with _Server(served) as server:
        monkeypatch.setenv("VAANI_VOICE_URL", server.url)
        with pytest.raises(ModelUnavailable, match="unsafe"):
            voices.ensure_voice_weights()
    assert not (home / ".cache" / "escape.txt").exists()


def test_concurrent_first_calls_download_once(fresh, monkeypatch):
    _, home, served = fresh
    results, errors = [], []
    with _Server(served) as server:
        monkeypatch.setenv("VAANI_VOICE_URL", server.url)

        def work():
            try:
                results.append(voices.ensure_voice_weights())
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=work) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors
        assert results == [cache_pack(home)] * 4
        assert server.hits == 1


def test_explicit_voice_dir_is_used(fresh, monkeypatch, tmp_path):
    _, _, served = fresh
    target = tmp_path / "my-voices"
    monkeypatch.setenv("VAANI_VOICE_DIR", str(target))
    with _Server(served) as server:
        monkeypatch.setenv("VAANI_VOICE_URL", server.url)
        assert voices.ensure_voice_weights() == target
    assert voices.pack_dir() == target
    assert (target / "onnx" / "voices" / "step_int8.onnx").is_file()


def test_checkout_voices_win_over_download(fresh, monkeypatch):
    project, _, served = fresh
    local = project / voices.PACK / voices._WEIGHT_MARKER
    local.parent.mkdir(parents=True)
    local.write_bytes(b"local")
    with _Server(served) as server:
        monkeypatch.setenv("VAANI_VOICE_URL", server.url)
        assert voices.ensure_voice_weights().resolve() == (project / voices.PACK).resolve()
        assert server.hits == 0


def test_cli_download_voices(fresh, monkeypatch, capsys):
    from telugu_speech.server import main

    _, home, served = fresh
    with _Server(served) as server:
        monkeypatch.setenv("VAANI_VOICE_URL", server.url)
        main(["download-voices"])
        main(["download-voices"])
        assert server.hits == 1
    out = capsys.readouterr().out
    assert "Voices ready" in out and "already installed" in out
    assert voices._pack_complete(cache_pack(home))


def test_cli_download_voices_offline_fails(fresh, monkeypatch):
    from telugu_speech.server import main

    monkeypatch.setenv("VAANI_OFFLINE", "1")
    with pytest.raises(SystemExit) as info:
        main(["download-voices"])
    assert info.value.code == 1
