"""Fixture chung: registry giả + worker giả (respx) + thư mục cache/voices tạm."""
from __future__ import annotations

import atexit
import io
import json
import math
import os
import shutil
import tempfile
import wave

import httpx
import numpy as np
import pytest
import respx

if "VV_DATA" not in os.environ:          # lịch sử/nhật ký của test không ghi vào repo
    os.environ["VV_DATA"] = tempfile.mkdtemp(prefix="vv-data-")
    atexit.register(shutil.rmtree, os.environ["VV_DATA"], True)

REGISTRY_YAML = """
engines:
- {id: tts_a, kind: tts, name: TTS A, url: "http://tts-a.test", sample_rate: 22050, stream: sentence, realtime: true, rtf_cpu: 0.4, clone: false, license: MIT, tags: [fast, default-tts]}
- {id: tts_b, kind: tts, name: TTS B, url: "http://tts-b.test", sample_rate: 22050, stream: sentence, realtime: true, rtf_cpu: 0.8, clone: false, license: MIT, tags: []}
- {id: tts_q, kind: tts, name: TTS Q, url: "http://tts-q.test", sample_rate: 48000, stream: native, realtime: false, rtf_cpu: 1.3, clone: true, license: Apache-2.0, tags: [quality]}
- {id: tts_nc, kind: tts, name: TTS NC, url: "http://tts-nc.test", sample_rate: 22050, stream: sentence, realtime: false, rtf_cpu: 6, license: CC-BY-NC-4.0, tags: [batch]}
- {id: stt_a, kind: stt, name: STT A, url: "http://stt.test", engine: fast, stream: none, realtime: true, rtf_cpu: 0.1, license: MIT, tags: [fast, default-stt]}
- {id: stt_b, kind: stt, name: STT B, url: "http://stt.test", engine: acc, stream: none, realtime: false, rtf_cpu: 1.0, license: MIT, tags: [accurate]}
workers: {}
llm: {base_url: "http://llm.test/v1", model: "qwen3-test", system: "Trả lời ngắn."}
"""


def make_wav(seconds: float = 0.3, sr: int = 22050, freq: float = 440.0) -> bytes:
    n = int(seconds * sr)
    x = (0.3 * np.sin(2 * math.pi * freq * np.arange(n) / sr) * 32767).astype("<i2")
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(x.tobytes())
    return b.getvalue()


OWN_MODULES = {"test_api_openai", "test_history", "test_containers", "test_settings", "test_registry", "test_chunking_audio", "test_textnorm"}   # test của gateway core


@pytest.fixture(autouse=True)
def env(request, tmp_path, monkeypatch):
    if request.module.__name__.split(".")[-1] not in OWN_MODULES:      # test realtime/vad tự dựng môi trường (services giả)
        yield
        return
    from app import api_openai, config, history, services
    reg = tmp_path / "engines.yaml"
    reg.write_text(REGISTRY_YAML, encoding="utf-8")
    monkeypatch.setattr(config, "REGISTRY_FILE", reg)
    monkeypatch.setattr(services, "TTS_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(api_openai, "VOICES_DIR", tmp_path / "voices")
    monkeypatch.delenv("VV_COMMERCIAL", raising=False)
    monkeypatch.delenv("VV_HISTORY", raising=False)
    for k in ("VV_ADMIN_TOKEN", "VV_LLM_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "VV_DOCKER_URL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(history, "DATA_DIR", tmp_path / "data")
    history.reset()
    config.reset_registry_cache()
    services._gates.clear()
    services._clients.clear()
    yield
    config.reset_registry_cache()
    history.reset()


class Workers:
    """Worker giả: ghi lại các lời gọi, bật/tắt từng engine."""

    def __init__(self, router: respx.MockRouter):
        self.router = router
        self.calls: dict[str, list] = {}
        self.offline: set[str] = set()
        for name in ("tts-a", "tts-b", "tts-q", "tts-nc"):
            self._tts(name)
        self._stt()

    def _tts(self, name: str):
        host = f"http://{name}.test"

        def health(req):
            if name in self.offline:
                raise httpx.ConnectError("offline", request=req)
            return httpx.Response(200, json={"status": "ok"})

        def speech(req):
            if name in self.offline:
                raise httpx.ConnectError("offline", request=req)
            body = json.loads(req.content)
            self.calls.setdefault(name, []).append(body)
            if body.get("voice") == "bad":
                return httpx.Response(400, json={"error": {"message": "unknown voice"}})
            sr = 48000 if name == "tts-q" else 22050
            if body.get("stream_format") == "audio":      # native: header streaming + PCM
                from app import audio
                x = np.zeros(sr // 2, dtype=np.float32) + 0.1
                return httpx.Response(200, content=audio.wav_stream_header(sr) + audio.to_pcm16(x))
            return httpx.Response(200, content=make_wav(0.2 + 0.01 * len(body["input"]), sr))

        self.router.get(f"{host}/health").mock(side_effect=health)
        self.router.post(f"{host}/v1/audio/speech").mock(side_effect=speech)
        self.router.get(f"{host}/v1/voices").mock(return_value=httpx.Response(200, json=["a", "b"]))

    def _stt(self):
        def health(req):
            return httpx.Response(200, json={"engines": ["fast", "acc"], "loaded": []})

        def transcribe(req):
            self.calls.setdefault("stt", []).append(dict(req.url.params))
            return httpx.Response(200, json={"text": "xin chào việt nam", "ms": 100, "audio_s": 1.0, "load_ms": 0})

        self.router.get("http://stt.test/health").mock(side_effect=health)
        self.router.post("http://stt.test/transcribe").mock(side_effect=transcribe)


@pytest.fixture
def workers():
    with respx.mock(assert_all_called=False) as router:
        yield Workers(router)


@pytest.fixture
async def http(workers):
    from app.main import app
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gw.test") as c:
        yield c
