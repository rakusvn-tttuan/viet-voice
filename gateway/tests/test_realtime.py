"""Realtime WS tests: a real uvicorn server in a thread + a fake `app.services` (no engines needed)."""
import asyncio
import base64
import json
import threading
import time
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import uvicorn
import websockets
from fastapi import FastAPI

from app import services
from app.audio import decode_wav, resample, to_pcm16
from app.realtime import router
from app.realtime import session as session_mod
from app.realtime.sentences import SentenceBuffer
from app.vad import Vad

TESTSET = Path(__file__).resolve().parents[2] / "stt-testset"


# ------------------------------------------------------------------ fake services
class FakeServices:
    """Stands in for app.services.stt / llm_stream / tts_stream (patched onto the real module)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.stt_delay = 0.04
        self.stt_calls = 0
        self.stt_inflight = 0
        self.stt_max_inflight = 0
        self.llm_text = "Xin chào bạn. Hôm nay trời rất đẹp. Tôi có thể giúp gì cho bạn?"
        self.llm_delay = 0.03
        self.llm_fail = False
        self.tts_delay = 0.06
        self.tts_cancelled = 0
        self.llm_cancelled = 0
        self.tts_texts = []
        self.llm_messages = []

    async def stt(self, audio, sample_rate, model=None, priority=1):
        self.stt_calls += 1
        n = self.stt_calls
        self.stt_inflight += 1
        self.stt_max_inflight = max(self.stt_max_inflight, self.stt_inflight)
        try:
            await asyncio.sleep(self.stt_delay)
        finally:
            self.stt_inflight -= 1
        return services.SttResult(f"câu thử số {n}", "fake", self.stt_delay * 1000, len(audio) / sample_rate)

    async def llm_stream(self, messages, model=None, max_tokens=200):
        self.llm_messages.append(messages)
        if self.llm_fail:
            raise RuntimeError("llm down")
        try:
            words = self.llm_text.split(" ")
            for i, w in enumerate(words):
                await asyncio.sleep(self.llm_delay)
                yield w + (" " if i < len(words) - 1 else "")
        except asyncio.CancelledError:
            self.llm_cancelled += 1
            raise
        except GeneratorExit:
            self.llm_cancelled += 1
            raise

    async def tts_stream(self, text, model=None, voice=None, speed=1.0, normalize=True, priority=1):
        self.tts_texts.append(text)
        try:
            await asyncio.sleep(self.tts_delay)
            t = np.arange(int(22050 * 0.3)) / 22050
            pcm = to_pcm16((0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32))
            yield services.AudioChunk(pcm, 22050, "fake-tts", text)
        except (asyncio.CancelledError, GeneratorExit):
            self.tts_cancelled += 1
            raise


fake = FakeServices()


@pytest.fixture(scope="module")
def server():
    patches = [mock.patch.object(services, "stt", fake.stt),
               mock.patch.object(services, "llm_stream", fake.llm_stream),
               mock.patch.object(services, "tts_stream", fake.tts_stream),
               mock.patch.object(session_mod.Session, "_resolve_tts_sr", _fake_resolve_sr)]
    for p in patches:
        p.start()
    api = FastAPI()
    api.include_router(router)
    srv = uvicorn.Server(uvicorn.Config(api, host="127.0.0.1", port=0, log_level="warning", ws="websockets"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    port = srv.servers[0].sockets[0].getsockname()[1]
    yield f"ws://127.0.0.1:{port}/v1/realtime"
    srv.should_exit = True
    th.join(5)
    for p in patches:
        p.stop()


async def _fake_resolve_sr(self):
    self._tts_sr = 22050


@pytest.fixture(autouse=True)
def _reset():
    fake.reset()


# ------------------------------------------------------------------ helpers
def _load(p):
    x, sr = decode_wav(p.read_bytes())
    assert sr == 16000
    return x.astype(np.float32)


def _speech_files(n):
    files = sorted(TESTSET.glob("*.wav"))
    out = []
    for p in files:
        x = _load(p)
        pad = np.zeros(16000, np.float32)
        ev = Vad().feed(np.concatenate([pad[:4800], x, pad]))
        if [e[0] for e in ev] == ["start", "end"]:
            out.append(x)
        if len(out) == n:
            return out
    pytest.skip("need single-utterance files in stt-testset")


def silence(s):
    return np.zeros(int(16000 * s), np.float32)


class Client:
    def __init__(self, ws):
        self.ws = ws
        self.events = []

    async def send(self, type_, **kw):
        await self.ws.send(json.dumps({"type": type_, **kw}))

    async def audio(self, x, sr=16000, frame_ms=40, realtime=False):
        step = sr * frame_ms // 1000
        pcm = to_pcm16(x)
        for i in range(0, len(x) * 2, step * 2):
            await self.send("input_audio_buffer.append", audio=base64.b64encode(pcm[i:i + step * 2]).decode())
            if realtime:
                await asyncio.sleep(frame_ms / 1000)
            elif (i // (step * 2)) % 25 == 0:
                await asyncio.sleep(0)

    async def wait(self, type_, timeout=8, since=0, **match):
        """Next event of `type_` (matching fields) at index >= since; returns (index, event)."""
        end = time.monotonic() + timeout
        i = since
        while True:
            while i < len(self.events):
                ev = self.events[i]
                if ev["type"] == type_ and all(ev.get(k) == v for k, v in match.items()):
                    return i, ev
                i += 1
            left = end - time.monotonic()
            if left <= 0:
                raise AssertionError(f"timeout waiting for {type_} {match}; got {[e['type'] for e in self.events]}")
            try:
                raw = await asyncio.wait_for(self.ws.recv(), left)
            except asyncio.TimeoutError:
                continue
            self.events.append(json.loads(raw))

    def types(self):
        return [e["type"] for e in self.events]


@pytest.fixture
async def client(server):
    async with websockets.connect(server, max_size=None) as ws:
        c = Client(ws)
        await c.wait("session.created")
        yield c


# ------------------------------------------------------------------ tests
async def test_transcription_mode_partial_and_final(client):
    x = _speech_files(1)[0]
    await client.audio(np.concatenate([silence(0.3), x, silence(1.2)]))
    _, done = await client.wait("conversation.item.input_audio_transcription.completed")
    t = client.types()
    assert t.index("input_audio_buffer.speech_started") < t.index("input_audio_buffer.speech_stopped") \
        < t.index("conversation.item.input_audio_transcription.completed")
    assert "response.created" not in t
    assert done["transcript"].startswith("câu thử số") and done["stt_ms"] > 0
    deltas = [e for e in client.events if e["type"].endswith("transcription.delta")]
    assert deltas and all(d["partial"] and d["text"] for d in deltas)
    assert all(d["item_id"] == done["item_id"] for d in deltas)


async def test_agent_mode_full_turn(client):
    x = _speech_files(1)[0]
    await client.send("session.update", session={"mode": "agent", "voice": "v1", "tts_model": "fake-tts"})
    _, upd = await client.wait("session.updated")
    assert upd["session"]["mode"] == "agent" and upd["session"]["voice"] == "v1"
    await client.audio(np.concatenate([silence(0.3), x, silence(1.2)]))
    _, done = await client.wait("response.done")
    t = client.types()
    assert done["response"]["status"] == "completed"
    for ev in ("response.created", "response.text.delta", "response.audio.delta", "response.audio_transcript.done"):
        assert ev in t
    assert t.index("response.created") < t.index("response.text.delta") < t.index("response.done")
    u = done["usage"]
    assert u["llm_ms"] > 0 and u["tts_ms"] > 0 and u["ttfb_ms"] > 0 and u["stt_ms"] > 0, u
    audio = [e for e in client.events if e["type"] == "response.audio.delta"]
    assert len(audio) == len(fake.tts_texts) >= 2 and audio[0]["sample_rate"] == 22050   # one chunk per sentence
    assert len(base64.b64decode(audio[0]["audio"])) == int(22050 * 0.3) * 2
    assert " ".join(fake.tts_texts) == fake.llm_text                       # short sentences merge ("Xin chào bạn." < 14 chars)
    sys_msg = fake.llm_messages[0]
    _, comp = await client.wait("conversation.item.input_audio_transcription.completed")
    assert sys_msg[0]["role"] == "system" and sys_msg[-1] == {"role": "user", "content": comp["transcript"]}


async def test_switch_mode_within_session(client):
    xs = _speech_files(2)
    await client.audio(np.concatenate([silence(0.3), xs[0], silence(1.2)]))
    i, _ = await client.wait("conversation.item.input_audio_transcription.completed")
    assert "response.created" not in client.types()                      # transcription: no agent
    await client.send("session.update", session={"mode": "agent"})
    await client.wait("session.updated", since=i, timeout=3)
    await client.audio(np.concatenate([silence(0.3), xs[1], silence(1.2)]))
    j, _ = await client.wait("response.done", since=i)
    # back to transcription: the next utterance is only transcribed
    await client.send("session.update", session={"mode": "transcription"})
    n_resp = client.types().count("response.created")
    await client.audio(np.concatenate([silence(0.3), xs[0], silence(1.2)]))
    await client.wait("conversation.item.input_audio_transcription.completed", since=j + 1)
    await asyncio.sleep(0.3)
    assert client.types().count("response.created") == n_resp


async def test_barge_in_cancels_llm_and_tts(client):
    xs = _speech_files(2)
    fake.llm_delay = 0.25                     # slow LLM: still talking when the user interrupts
    await client.send("session.update", session={"mode": "agent"})
    await client.audio(np.concatenate([silence(0.3), xs[0], silence(1.2)]))
    i, _ = await client.wait("response.created")
    await client.wait("response.text.delta", since=i)
    await client.audio(np.concatenate([xs[1][: 16000 * 2]]))              # user starts speaking again
    k, canc = await client.wait("response.cancelled", since=i)
    assert canc["reason"] == "barge_in"
    _, done = await client.wait("response.done", since=i)
    assert done["response"]["status"] == "cancelled"
    await asyncio.sleep(0.2)
    assert fake.llm_cancelled >= 1


async def test_client_response_cancel(client):
    x = _speech_files(1)[0]
    fake.llm_delay = 0.3
    await client.send("session.update", session={"mode": "agent"})
    await client.audio(np.concatenate([silence(0.3), x, silence(1.2)]))
    i, _ = await client.wait("response.created")
    await client.send("response.cancel")
    _, canc = await client.wait("response.cancelled", since=i)
    assert canc["reason"] == "client"
    _, done = await client.wait("response.done", since=i)
    assert done["response"]["status"] == "cancelled"


async def test_llm_error_keeps_socket_open(client):
    xs = _speech_files(1)
    fake.llm_fail = True
    await client.send("session.update", session={"mode": "agent"})
    await client.audio(np.concatenate([silence(0.3), xs[0], silence(1.2)]))
    _, err = await client.wait("error")
    assert err["error"]["code"] == "llm_error"
    _, done = await client.wait("response.done")
    assert done["response"]["status"] == "failed"
    # still alive: next turn works
    fake.llm_fail = False
    n = len(client.events)
    await client.audio(np.concatenate([silence(0.3), xs[0], silence(1.2)]))
    await client.wait("response.done", since=n)


async def test_slow_engine_never_queues_partials(client):
    x = _speech_files(1)[0]
    fake.stt_delay = 2.5                       # engine slower than the 1 s partial cadence
    await client.audio(np.concatenate([silence(0.3), x]), realtime=False)
    await asyncio.sleep(0.3)
    assert fake.stt_max_inflight == 1          # one partial in flight, the rest skipped
    assert 1 <= fake.stt_calls <= 2


async def test_input_sample_rate_24k_and_unknown_event(client):
    x = _speech_files(1)[0]
    await client.send("session.update", session={"input_sample_rate": 24000})
    await client.wait("session.updated")
    await client.audio(resample(np.concatenate([silence(0.3), x, silence(1.2)]), 16000, 24000), sr=24000)
    await client.wait("conversation.item.input_audio_transcription.completed")
    await client.send("bogus.event")
    _, err = await client.wait("error")
    assert err["error"]["code"] == "unknown_event"


async def test_binary_frames_and_commit(client):
    x = _speech_files(1)[0]
    pcm = to_pcm16(np.concatenate([silence(0.3), x[: 16000 * 3]]))
    for i in range(0, len(pcm), 1280):
        await client.ws.send(pcm[i:i + 1280])
        await asyncio.sleep(0)
    await client.wait("input_audio_buffer.speech_started")
    await client.send("input_audio_buffer.commit")
    await client.wait("input_audio_buffer.speech_stopped")
    await client.wait("conversation.item.input_audio_transcription.completed")


def test_sentence_buffer():
    sb = SentenceBuffer()
    out = []
    for d in "Hôm nay VN-Index tăng 12.5 điểm, thanh khoản đạt hơn 20 nghìn tỷ đồng. Bạn thấy sao? Ổn chứ!".split(" "):
        out += sb.push(d + " ")
    out += sb.flush()
    assert out[0].startswith("Hôm nay VN-Index tăng 12.5 điểm,")          # first clause may break at the comma
    assert "12.5" in out[0]
    assert out[-1] == "Ổn chứ!" or out[-1].endswith("Ổn chứ!")
    assert " ".join(out).replace("  ", " ").count("?") == 1
    sb = SentenceBuffer()
    assert sb.push("**Xin chào** bạn nhé.") == []                       # '.' waits for the next char
    assert sb.push(" Tiếp") == ["Xin chào bạn nhé."]
    sb = SentenceBuffer()
    assert sb.push("Giá là 12.") == [] and sb.push("5 nghìn đồng nhé. ") == ["Giá là 12.5 nghìn đồng nhé."]
