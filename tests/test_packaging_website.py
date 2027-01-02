from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote

import pytest
from fastapi.testclient import TestClient

from telugu_speech.api.main import app
from telugu_speech.tts import voices

ROOT = Path(__file__).resolve().parents[1]


class PanelParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.elements = {}
        self.icons = []
        self.meta = {}

    def handle_starttag(self, tag, attrs):
        data = dict(attrs)
        if data.get("id"):
            self.elements[data["id"]] = (tag, data)
        if tag == "link" and data.get("rel") == "icon":
            self.icons.append(data)
        if tag == "meta" and data.get("name"):
            self.meta[data["name"]] = data.get("content")


def parse(html):
    parser = PanelParser()
    parser.feed(html)
    return parser


def test_favicon_is_served_inline():
    client = TestClient(app)
    response = client.get("/favicon.ico")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/svg+xml")
    assert "<svg" in response.text
    assert client.head("/favicon.ico").status_code == 200

    icons = parse((ROOT / "index.html").read_text(encoding="utf-8")).icons
    assert len(icons) == 1
    prefix = "data:image/svg+xml,"
    assert icons[0]["href"].startswith(prefix)
    assert unquote(icons[0]["href"][len(prefix):]) == response.text


def test_static_site_has_connection_panel():
    static = (ROOT / "index.html").read_text(encoding="utf-8")
    page = parse(static)
    assert "vaanix-api" not in page.meta
    tag, panel = page.elements["static-api"]
    assert tag == "form"
    assert "hidden" in panel  # Shown only when the page is not served by the API.
    assert page.elements["api-url"][1]["value"] == "http://127.0.0.1:8030"
    assert page.elements["api-open"][1]["href"] == "http://127.0.0.1:8030/"
    assert "apiPanel.hidden = false" in static
    assert "apiPanel.addEventListener" in static
    assert "Connect to your VaaniX server at " in static

    served = TestClient(app).get("/")
    assert served.status_code == 200
    assert parse(served.text).meta["vaanix-api"] == "same-origin"


def make_pack(path):
    marker = path / voices._WEIGHT_MARKER
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_bytes(b"test voice weights")
    config = path / "voices" / "voices.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text("{}", encoding="utf-8")
    return path


@pytest.fixture
def isolated_voices(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    package = tmp_path / "package" / "telugu_speech"
    (package / "tts").mkdir(parents=True)
    monkeypatch.chdir(project)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("VAANIX_VOICE_DIR", raising=False)
    monkeypatch.setenv("VAANIX_NO_VOICE_DOWNLOAD", "1")
    monkeypatch.setattr(voices, "__file__", str(package / "tts" / "voices.py"))
    return project, home, package


def test_current_voice_folder_wins(isolated_voices):
    project, _, _ = isolated_voices
    current = make_pack(project / voices.PACK)
    make_pack(project / voices.LEGACY_PACK)
    assert voices.pack_dir(project) == current
    assert voices.pack_dir().resolve() == current.resolve()


@pytest.mark.parametrize("pointer", [False, True])
def test_legacy_voice_folder_fallback(isolated_voices, pointer):
    project, _, _ = isolated_voices
    legacy = make_pack(project / voices.LEGACY_PACK)
    if pointer:
        marker = project / voices.PACK / voices._WEIGHT_MARKER
        marker.parent.mkdir(parents=True)
        marker.write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
    assert voices.pack_dir(project) == legacy
    assert voices.pack_dir().resolve() == legacy.resolve()
    assert voices.pack_ready(project)


def test_legacy_bundled_voice_fallback(isolated_voices):
    _, _, package = isolated_voices
    legacy = make_pack(package / "_voices" / voices.LEGACY_PACK_NAME)
    assert voices.pack_dir() == legacy
    current = make_pack(package / "_voices" / voices.PACK.name)
    assert voices.pack_dir() == current


def test_legacy_user_cache_fallback(isolated_voices):
    _, home, _ = isolated_voices
    cache = home / ".cache" / "vaanix"
    assert voices._voice_cache() == cache / "vaanix-voice-te"
    legacy = make_pack(cache / voices.LEGACY_PACK_NAME)
    assert voices._voice_cache() == legacy
    assert voices.ensure_voice_weights() == legacy
    current = make_pack(cache / "vaanix-voice-te")
    assert voices._voice_cache() == current
    assert voices.ensure_voice_weights() == current


def test_explicit_voice_directory_is_respected(isolated_voices, monkeypatch, tmp_path):
    _, home, _ = isolated_voices
    make_pack(home / ".cache" / "vaanix" / voices.LEGACY_PACK_NAME)
    override = tmp_path / "custom"
    monkeypatch.setenv("VAANIX_VOICE_DIR", str(override))
    assert voices._voice_cache() == override


def test_cli_serve_sets_options(monkeypatch):
    import os
    from telugu_speech.api import main as api_main
    from telugu_speech.server import main

    calls = []
    keys = ("VAANI_HOST", "VAANI_PORT", "VAANI_CORS_ORIGINS")
    for key in keys:
        monkeypatch.setenv(key, "")
    monkeypatch.setattr(api_main, "main", lambda *a, **k: calls.append({key: os.environ[key] for key in keys}))
    main(["serve", "--host", "127.0.0.1", "--port", "8034",
          "--cors-origin", "http://127.0.0.1:8080"])
    assert calls == [{
        "VAANI_HOST": "127.0.0.1",
        "VAANI_PORT": "8034",
        "VAANI_CORS_ORIGINS": "http://127.0.0.1:8080",
    }]
    with pytest.raises(SystemExit):
        main(["serve", "--port", "70000"])
