"""Integration tests for the lightweight browser DAW server (`daw_web`)."""
from __future__ import annotations

import io
import json
import threading
import urllib.error
import urllib.request
import wave
from typing import Any

import pytest

from daw_adapters import default_registry
from daw_core import ChordEvent, Project
from daw_web import create_server


def _http_request(url: str, *, method: str = "GET", body: dict[str, Any] | None = None) -> tuple[int, bytes, dict[str, str]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read(), dict(resp.headers.items())
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), dict(exc.headers.items())


@pytest.fixture()
def web_server(tmp_path):
    proj_dir = tmp_path / "web-demo.daw"
    srv = create_server(
        proj_dir,
        host="127.0.0.1",
        port=0,
        init_if_missing=True,
        name="Web Demo",
        bpm=120.0,
        key="G",
    )
    host, port = srv.server_address
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://{host}:{port}", proj_dir
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)


def test_daw_web_static_api_audio_pins_and_external_reload(web_server):
    base_url, proj_dir = web_server

    # 1. Static frontend assets serve cleanly
    for path, snippet in (
        ("/", "daw — Hybrid Generative DAW".encode("utf-8")),
        ("/static/style.css", b"--header-w"),
        ("/static/app.js", b"AudioContext"),
    ):
        status, raw, _ = _http_request(base_url + path)
        assert status == 200
        assert snippet in raw

    # 2. Initial project state
    status, raw, _ = _http_request(base_url + "/api/project")
    assert status == 200
    proj_json = json.loads(raw)
    assert proj_json["name"] == "Web Demo"
    assert proj_json["bpm"] == 120.0

    # 3. Add track, set chords, render bars 1..5
    status, raw, _ = _http_request(
        base_url + "/api/tracks",
        method="POST",
        body={"track_id": "keys", "name": "Keys", "role": "keys", "adapter": "builtin_synth"},
    )
    assert status == 201

    status, _, _ = _http_request(
        base_url + "/api/chords",
        method="POST",
        body={
            "start_bar": 1,
            "end_bar": 5,
            "chords": [{"bar": 1, "symbol": "Gmaj7"}, {"bar": 3, "symbol": "D7"}],
        },
    )
    assert status == 200

    status, raw, _ = _http_request(
        base_url + "/api/tracks/keys/render",
        method="POST",
        body={"start_bar": 1, "end_bar": 5, "seed": 1},
    )
    assert status == 200
    take1_id = json.loads(raw)["take"]["id"]

    # 4. Waveform peaks + valid 48 kHz stereo PCM16 WAV streaming for WebAudio
    status, raw, _ = _http_request(base_url + "/api/tracks/keys/peaks?bins=120")
    assert status == 200
    peaks_data = json.loads(raw)
    assert len(peaks_data["peaks"]) == 120
    assert any(mx > 0.01 for _, mx in peaks_data["peaks"])

    status, wav_raw, headers = _http_request(base_url + "/api/tracks/keys/audio")
    assert status == 200
    assert headers.get("Content-Type") == "audio/wav"
    assert "ETag" in headers
    with wave.open(io.BytesIO(wav_raw), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 48000
        # 4 bars at 120 BPM = 8.0 s = 384,000 samples
        assert wf.getnframes() == 384000

    # 5. Piano roll symbolic notes + ABC score edit -> marks clip stale
    status, raw, _ = _http_request(
        base_url + "/api/tracks/keys/symbolic",
        method="POST",
        body={
            "start_bar": 1,
            "end_bar": 5,
            "notes": [{"id": "n1", "bar": 1, "beat": 1.0, "duration_beats": 2.0, "pitch": 67, "velocity": 100}],
        },
    )
    assert status == 200
    assert json.loads(raw)["project"]["tracks"][0]["clips"][0]["stale"] is True

    status, raw, _ = _http_request(base_url + "/api/tracks/keys/symbolic")
    assert status == 200
    assert json.loads(raw)["notes"][0]["pitch"] == 67

    status, _, _ = _http_request(
        base_url + "/api/tracks/keys/abc",
        method="POST",
        body={"abc": "X:1\nM:4/4\nL:1/16\nK:C\nV: Vocal\n\"Gmaj7\"G16|\n"},
    )
    assert status == 200

    # 6. Re-render -> second take -> switch back via A/B select-take
    status, raw, _ = _http_request(
        base_url + "/api/tracks/keys/render",
        method="POST",
        body={"start_bar": 1, "end_bar": 5, "seed": 2},
    )
    assert status == 200
    proj_after = json.loads(raw)["project"]
    clip_id = proj_after["tracks"][0]["clips"][0]["id"]
    assert len(proj_after["tracks"][0]["clips"][0]["takes"]) == 2

    status, raw, _ = _http_request(
        base_url + "/api/tracks/keys/select-take",
        method="POST",
        body={"clip_id": clip_id, "take_id": take1_id},
    )
    assert status == 200
    assert json.loads(raw)["clip"]["active_take_id"] == take1_id

    # 7. Mix controls + Pin enforcement (409 Conflict on pinned render)
    status, raw, _ = _http_request(
        base_url + "/api/tracks/keys/mix",
        method="POST",
        body={"gain_db": -3.0, "pan": -0.25, "mute": False, "solo": True},
    )
    assert status == 200
    assert json.loads(raw)["mix"]["gain_db"] == -3.0

    status, _, _ = _http_request(
        base_url + "/api/tracks/keys/pin",
        method="POST",
        body={"start_bar": 1, "end_bar": 3, "lock_audio": True, "lock_symbolic": True},
    )
    assert status == 200

    status, raw, _ = _http_request(
        base_url + "/api/tracks/keys/render",
        method="POST",
        body={"start_bar": 1, "end_bar": 3},
    )
    assert status == 409
    assert json.loads(raw)["type"] == "PinnedRegionError"

    # Unpinned bars [3, 5) can be inpainted cleanly
    status, raw, _ = _http_request(
        base_url + "/api/tracks/keys/inpaint",
        method="POST",
        body={"start_bar": 3, "end_bar": 5, "params": {"backend": "dsp"}},
    )
    assert status == 200

    # 8. Bounce
    status, raw, _ = _http_request(base_url + "/api/bounce", method="POST", body={"export_stems": False})
    assert status == 200
    assert json.loads(raw)["metrics"]["samples"] == 384000

    # 9. External CLI/MCP modification on disk is automatically picked up by daw_web!
    ext_proj = Project.open(proj_dir, registry=default_registry())
    ext_proj.edit_chords(1, 5, [ChordEvent(0, "Em9")])
    new_rev = ext_proj.save()

    status, raw, _ = _http_request(base_url + "/api/project")
    assert status == 200
    reloaded = json.loads(raw)
    assert reloaded["revision"] == new_rev
    assert reloaded["chords"][0]["symbol"] == "Em9"
