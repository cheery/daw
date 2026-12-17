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
from daw_core import ChordEvent, GenerateRequest, PlanResult, Project, RenderResult
from daw_core.store import write_audio_file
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

    # 8. Bounce + download endpoint + path-traversal rejection
    status, raw, _ = _http_request(base_url + "/api/bounce", method="POST", body={"export_stems": False})
    assert status == 200
    bounce_data = json.loads(raw)
    assert bounce_data["metrics"]["samples"] == 384000
    assert bounce_data["download_url"].startswith("/api/bounces/")

    status, dl_bytes, dl_headers = _http_request(base_url + bounce_data["download_url"])
    assert status == 200
    assert dl_bytes[:4] == b"RIFF"
    assert "attachment" in dl_headers.get("Content-Disposition", "")

    status, _, _ = _http_request(base_url + "/api/bounces/..%2Fproject.json")
    assert status == 404

    # 9. External CLI/MCP modification on disk is automatically picked up by daw_web!
    ext_proj = Project.open(proj_dir, registry=default_registry())
    ext_proj.edit_chords(1, 5, [ChordEvent(0, "Em9")])
    new_rev = ext_proj.save()

    status, raw, _ = _http_request(base_url + "/api/project")
    assert status == 200
    reloaded = json.loads(raw)
    assert reloaded["revision"] == new_rev
    assert reloaded["chords"][0]["symbol"] == "Em9"


def test_daw_web_ingest_plan_and_explode_endpoints(tmp_path):
    import numpy as np

    class FakePlannerGen:
        name = "fake_planner"
        requires_gpu = False

        def plan(self, req: GenerateRequest) -> PlanResult:
            return PlanResult(abc='X:1\nM:4/4\nL:1/16\nK:G\nV: Vocal\n"Gmaj7"G16|\n', adapter=self.name, seed=req.seed)

        def generate(self, req: GenerateRequest) -> RenderResult:
            return RenderResult(audio=np.zeros((req.duration_samples, 2), dtype=np.float32), sample_rate=req.sample_rate, adapter=self.name)

    reg = default_registry()
    reg.register_generator(FakePlannerGen())
    proj_dir = tmp_path / "web-ux.daw"
    srv = create_server(proj_dir, host="127.0.0.1", port=0, registry=reg, init_if_missing=True, name="UX Test", bpm=120.0, key="G")
    host, port = srv.server_address
    base_url = f"http://{host}:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # 1. Binary upload to POST /api/ingest
        wav_path = tmp_path / "riff.wav"
        t = np.arange(48000 * 4, dtype=np.float32) / 48000.0
        sig = (0.25 * np.sin(2.0 * np.pi * 196.0 * t)).astype(np.float32)
        write_audio_file(wav_path, np.stack([sig, sig], axis=-1), 48000)

        req_ing = urllib.request.Request(
            f"{base_url}/api/ingest?filename=riff.wav&role=guitar&start_bar=1&pin=1&transcribe=1&transcriber_backend=dsp",
            data=wav_path.read_bytes(),
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        with urllib.request.urlopen(req_ing, timeout=15) as resp:
            assert resp.status == 201
            ing = json.loads(resp.read())
            assert ing["track_id"] == "riff"
            assert ing["clip"]["start_bar"] == 1 and ing["clip"]["end_bar"] == 3

        # 2. Plan symbolic score.abc via POST /api/tracks/<id>/plan
        status, _, _ = _http_request(
            f"{base_url}/api/tracks",
            method="POST",
            body={"track_id": "draft", "name": "Draft", "role": "other", "adapter": "fake_planner"},
        )
        assert status == 201

        status, raw, _ = _http_request(
            f"{base_url}/api/tracks/draft/plan",
            method="POST",
            body={"start_bar": 1, "end_bar": 3, "adapter": "fake_planner", "seed": 42},
        )
        assert status == 200
        plan_resp = json.loads(raw)
        assert '"Gmaj7"G16|' in plan_resp["plan"]["abc"]

        # 3. Explode track via POST /api/explode
        status, raw, _ = _http_request(
            f"{base_url}/api/explode",
            method="POST",
            body={
                "source_track_id": "riff",
                "start_bar": 1,
                "end_bar": 3,
                "separator_params": {"backend": "dsp"},
                "transcriber_params": {"backend": "dsp"},
            },
        )
        assert status == 200
        exp = json.loads(raw)
        assert exp["report"]["muted_source"] is True
        assert "bass" in exp["report"]["stems"]
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)
