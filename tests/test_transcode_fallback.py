"""Regression tests: PyAV fallback for mp3/opus/flac output, and idle worker sweep."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path
import subprocess
import wave

import numpy as np
import pytest

from telugu_speech.api import main as api_main
from telugu_speech.api import routes_openai


def _write_wav(path: Path, seconds: float = 1.0, rate: int = 24000) -> Path:
    t = np.arange(int(seconds * rate)) / rate
    pcm = (0.3 * np.sin(2 * np.pi * 220 * t) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm.tobytes())
    return path


def _decode(data: bytes) -> tuple[str, int, int, float]:
    import av

    with av.open(io.BytesIO(data)) as container:
        stream = container.streams.audio[0]
        samples = sum(frame.samples for frame in container.decode(audio=0))
        return stream.codec_context.name, stream.rate, stream.channels, samples / stream.rate


def _broken_ffmpeg(*_args, **_kwargs):
    return subprocess.CompletedProcess(args=["ffmpeg"], returncode=134, stdout=b"", stderr=b"dyld: Symbol not found")


@pytest.mark.parametrize("fmt,codec", [("mp3", "mp3"), ("opus", "opus"), ("flac", "flac")])
def test_broken_ffmpeg_falls_back_to_pyav(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fmt: str, codec: str) -> None:
    wav = _write_wav(tmp_path / "speech.wav")
    monkeypatch.setattr(routes_openai.shutil, "which", lambda _name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(routes_openai.subprocess, "run", _broken_ffmpeg)
    data = routes_openai._transcode_wav(wav, fmt)
    name, _rate, channels, duration = _decode(data)
    assert name.startswith(codec)
    assert channels == 1
    assert duration == pytest.approx(1.0, abs=0.15)


@pytest.mark.parametrize("fmt,codec", [("mp3", "mp3"), ("opus", "opus"), ("flac", "flac")])
def test_missing_ffmpeg_falls_back_to_pyav(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fmt: str, codec: str) -> None:
    wav = _write_wav(tmp_path / "speech.wav")
    monkeypatch.setattr(routes_openai.shutil, "which", lambda _name: None)
    data = routes_openai._transcode_wav(wav, fmt)
    name, _rate, channels, duration = _decode(data)
    assert name.startswith(codec)
    assert channels == 1
    assert duration == pytest.approx(1.0, abs=0.15)


def test_ffmpeg_crash_exception_falls_back_to_pyav(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    wav = _write_wav(tmp_path / "speech.wav")
    monkeypatch.setattr(routes_openai.shutil, "which", lambda _name: "/usr/bin/ffmpeg")

    def boom(*_args, **_kwargs):
        raise OSError("cannot execute")

    monkeypatch.setattr(routes_openai.subprocess, "run", boom)
    name, _rate, _channels, _duration = _decode(routes_openai._transcode_wav(wav, "mp3"))
    assert name.startswith("mp3")


def test_working_ffmpeg_result_is_used(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    wav = _write_wav(tmp_path / "speech.wav")
    monkeypatch.setattr(routes_openai.shutil, "which", lambda _name: "/usr/bin/ffmpeg")

    def fake_ffmpeg(cmd, **_kwargs):
        Path(cmd[-1]).write_bytes(b"FFMPEG-OUTPUT")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(routes_openai.subprocess, "run", fake_ffmpeg)
    monkeypatch.setattr(routes_openai, "_transcode_wav_pyav", lambda *_a: pytest.fail("PyAV should not run"))
    assert routes_openai._transcode_wav(wav, "mp3") == b"FFMPEG-OUTPUT"


def test_both_converters_failing_gives_clear_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    wav = _write_wav(tmp_path / "speech.wav")
    monkeypatch.setattr(routes_openai.shutil, "which", lambda _name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(routes_openai.subprocess, "run", _broken_ffmpeg)

    def pyav_fails(*_args):
        raise RuntimeError("no encoder")

    monkeypatch.setattr(routes_openai, "_transcode_wav_pyav", pyav_fails)
    with pytest.raises(routes_openai._ApiError) as info:
        routes_openai._transcode_wav(wav, "mp3")
    err = info.value
    assert err.status == 500
    assert err.code == "transcode_failed"
    assert "ffmpeg failed (exit code 134)" in err.message
    assert "response_format=wav" in err.message


def test_idle_worker_sweep_runs_noop_thread_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []

    async def no_sleep(_seconds: float) -> None:
        if len(calls) >= 3:
            raise asyncio.CancelledError

    async def fake_run_sync(func, *args, **kwargs):
        calls.append(func)
        return None

    import anyio

    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    monkeypatch.setattr(anyio.to_thread, "run_sync", fake_run_sync)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(api_main._sweep_idle_worker_threads())
    assert calls == [int, int, int]
    assert api_main._IDLE_THREAD_SWEEP_SECS <= 30


def test_lifespan_starts_and_stops_idle_worker_sweep(monkeypatch: pytest.MonkeyPatch) -> None:
    started = asyncio.Event()

    async def fake_sweep() -> None:
        started.set()
        await asyncio.sleep(3600)

    monkeypatch.setattr(api_main, "_sweep_idle_worker_threads", fake_sweep)

    async def run() -> bool:
        async with api_main._lifespan(api_main.app):
            await asyncio.wait_for(started.wait(), 2)
            tasks = [t for t in asyncio.all_tasks() if t.get_coro().__name__ == "fake_sweep"]
            assert tasks
        await asyncio.sleep(0)
        return all(t.cancelled() or t.done() for t in tasks)

    assert asyncio.run(run())
