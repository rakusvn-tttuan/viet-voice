import asyncio
import base64
import json

import httpx
import numpy as np
import pytest

from app import audio, services
from conftest import make_wav


def parse_sse(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        ev, data = "message", ""
        for line in block.splitlines():
            if line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                data += line[5:].strip()
        if data:
            out.append((ev, json.loads(data)))
    return out


TEXT = "Chào bạn, hôm nay VN-Index tăng 12,5 điểm. Mời bạn kiểm tra kết quả giao dịch trong ngày."


# ---------------------------------------------------------------- models / lỗi
async def test_models(http):
    r = await http.get("/v1/models")
    assert r.status_code == 200
    d = {m["id"]: m for m in r.json()["data"]}
    assert d["tts_a"]["metadata"]["online"] is True and d["tts_a"]["metadata"]["rtf_cpu"] == 0.4
    assert d["tts-fast"]["metadata"]["resolves_to"] == "tts_a"
    assert d["stt-accurate"]["metadata"]["resolves_to"] == "stt_b"


async def test_error_shapes(http):
    r = await http.post("/v1/audio/speech", json={"input": "  "})
    assert r.status_code == 400
    e = r.json()["error"]
    assert e["code"] == "empty_input" and {"message", "type", "code"} <= set(e)
    r = await http.post("/v1/audio/speech", json={"input": "xin chào", "model": "nope"})
    assert r.status_code == 404 and r.json()["error"]["code"] == "model_not_found"
    r = await http.post("/v1/audio/speech", json={"input": "x", "response_format": "mp3"})
    assert r.status_code == 400
    r = await http.post("/v1/audio/speech", json={"model": "tts_a"})            # thiếu input
    assert r.status_code == 400 and "error" in r.json()
    r = await http.get("/v1/khong-co")
    assert r.status_code == 404 and "error" in r.json()


# ---------------------------------------------------------------- speech
async def test_speech_wav(http, workers):
    r = await http.post("/v1/audio/speech", json={"model": "tts-fast", "input": TEXT})
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
    assert r.headers["x-engine"] == "tts_a" and r.headers["x-sample-rate"] == "22050"
    x, sr = audio.decode_wav(r.content)
    assert sr == 22050 and len(x) > 0.4 * sr
    sent = [c["input"] for c in workers.calls["tts-a"]]
    assert any("mười hai phẩy năm" in s and "vi en in đếch" in s for s in sent)   # đã chuẩn hoá trước khi gọi worker
    assert all(c["response_format"] == "wav" for c in workers.calls["tts-a"])


async def test_speech_no_normalize(http, workers):
    await http.post("/v1/audio/speech", json={"model": "tts_a", "input": "VN-Index 12,5 điểm", "normalize": False})
    assert workers.calls["tts-a"][0]["input"] == "VN-Index 12,5 điểm"


async def test_speech_pcm(http):
    r = await http.post("/v1/audio/speech", json={"model": "tts_a", "input": "Xin chào các bạn", "response_format": "pcm"})
    assert r.headers["content-type"] == "audio/pcm"
    assert r.content[:4] != b"RIFF" and len(r.content) % 2 == 0


async def test_speech_cache(http, workers):
    body = {"model": "tts_a", "input": "Xin chào các bạn đến với buổi thử nghiệm."}
    r1 = await http.post("/v1/audio/speech", json=body)
    n = len(workers.calls["tts-a"])
    r2 = await http.post("/v1/audio/speech", json=body)
    assert len(workers.calls["tts-a"]) == n                          # lần hai lấy từ cache, không gọi worker
    assert r1.headers["x-cached"] == "0" and r2.headers["x-cached"] == "1"
    assert r1.content == r2.content
    await http.post("/v1/audio/speech", json={**body, "voice": "a"})  # khác giọng → khoá cache khác
    assert len(workers.calls["tts-a"]) == n + 1


async def test_speech_stream_audio(http):
    async with http.stream("POST", "/v1/audio/speech", json={"model": "tts_a", "input": TEXT, "stream_format": "audio"}) as r:
        assert r.status_code == 200 and r.headers["x-sample-rate"] == "22050"
        body = b"".join([c async for c in r.aiter_bytes()])
    assert body[:4] == b"RIFF" and int.from_bytes(body[40:44], "little") == 0xFFFFFFFF
    x, sr = audio.decode_wav(body)
    assert sr == 22050 and len(x) > 0.5 * sr


async def test_speech_stream_audio_pcm(http):
    async with http.stream("POST", "/v1/audio/speech", json={"model": "tts_a", "input": TEXT, "stream_format": "audio",
                                                             "response_format": "pcm"}) as r:
        body = b"".join([c async for c in r.aiter_bytes()])
    assert body[:4] != b"RIFF" and len(body) > 10000


async def test_speech_sse(http):
    r = await http.post("/v1/audio/speech", json={"model": "tts_a", "input": TEXT, "stream_format": "sse"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    ev = parse_sse(r.text)
    deltas = [d for e, d in ev if e == "speech.audio.delta"]
    assert len(deltas) == 2                                            # hai câu → hai chunk
    assert all(d["type"] == "speech.audio.delta" and d["sample_rate"] == 22050 for d in deltas)
    pcm = b"".join(base64.b64decode(d["audio"]) for d in deltas)
    assert len(pcm) > 20000 and len(pcm) % 2 == 0
    assert ev[-1][0] == "speech.audio.done" and ev[-1][1]["usage"]["chunks"] == 2
    assert ev[-1][1]["usage"]["audio_seconds"] == pytest.approx(len(pcm) / 2 / 22050, abs=0.01)


async def test_speech_sse_segment_queue(http):
    """Hàng đợi đoạn quan sát được: speech.segments (kế hoạch) rồi speech.segment running/done cho từng câu."""
    r = await http.post("/v1/audio/speech", json={"model": "tts_a", "input": TEXT, "stream_format": "sse"})
    ev = parse_sse(r.text)
    names = [e for e, _ in ev]
    plan = next(d for e, d in ev if e == "speech.segments")
    assert names.index("speech.segments") < names.index("speech.audio.delta")
    assert plan["total"] == 2 and len(plan["segments"]) == 2
    segs = [d for e, d in ev if e == "speech.segment"]
    assert sorted((d["index"], d["state"]) for d in segs) == [(0, "done"), (0, "running"), (1, "done"), (1, "running")]
    # "done" của một đoạn tới sau chunk cuối của đoạn đó (UI phát theo câu dựa vào thứ tự này)
    order = [(e, d.get("segment", d.get("index")), d.get("state")) for e, d in ev if e in ("speech.audio.delta", "speech.segment")]
    for i in (0, 1):
        last_chunk = max(k for k, x in enumerate(order) if x[0] == "speech.audio.delta" and x[1] == i)
        assert order.index(("speech.segment", i, "done")) > last_chunk
    d0 = next(d for d in segs if d["state"] == "done")
    assert d0["audio_s"] > 0 and d0["engine"] == "tts_a" and d0["cached"] is False
    assert [d["segment"] for e, d in ev if e == "speech.audio.delta"] == [0, 1]
    tts_job = [j for j in services.bus.jobs if j["kind"] == "tts"][-1]
    assert tts_job["segments"] == {"total": 2, "done": 2, "current": 1}


async def test_tts_stream_on_progress_order(workers):
    evs = []
    chunks = [c async for c in services.tts_stream(TEXT, model="tts_a", on_progress=evs.append)]
    assert [c.index for c in chunks] == [0, 1]
    assert evs[0]["type"] == "plan" and sorted((e["index"], e["state"]) for e in evs[1:]) == [
        (0, "done"), (0, "running"), (1, "done"), (1, "running")]


async def test_speech_sse_native_engine(http, workers):
    r = await http.post("/v1/audio/speech", json={"model": "tts_q", "input": "Xin chào các bạn.", "stream_format": "sse"})
    ev = parse_sse(r.text)
    deltas = [d for e, d in ev if e == "speech.audio.delta"]
    assert deltas and deltas[0]["sample_rate"] == 48000
    assert workers.calls["tts-q"][0]["stream_format"] == "audio"       # gateway dùng stream gốc của worker


async def test_speech_worker_error_is_http_error(http):
    r = await http.post("/v1/audio/speech", json={"model": "tts_a", "input": "Xin chào", "voice": "bad"})
    assert r.status_code == 400 and "unknown voice" in r.json()["error"]["message"]
    r = await http.post("/v1/audio/speech", json={"model": "tts_a", "input": "Xin chào", "voice": "bad", "stream_format": "sse"})
    assert r.status_code == 400                                         # lỗi trước chunk đầu → mã HTTP thật, không phải SSE


async def test_speech_fallback_header(http, workers):
    workers.offline.add("tts-q")
    r = await http.post("/v1/audio/speech", json={"model": "tts_q", "input": "Xin chào các bạn."})
    assert r.status_code == 200 and r.headers["x-engine"] == "tts_a"


async def test_speech_fallback_when_call_fails_after_health_ok(http, workers):
    """Health còn ổn (cache 2 s) nhưng lời gọi lỗi kết nối → thử engine dự phòng, bỏ giọng riêng của engine cũ."""
    from app.config import load_registry
    reg = load_registry()
    assert reg.health(reg.get("tts_a"))                 # nạp cache health: online
    workers.offline.add("tts-a")                        # rồi mới chết
    r = await http.post("/v1/audio/speech", json={"model": "tts_a", "input": "Xin chào các bạn", "voice": "a"})
    assert r.status_code == 200 and r.headers["x-engine"] == "tts_b"
    assert workers.calls["tts-b"][0].get("voice") is None
    assert not reg.health(reg.get("tts_a"))             # engine lỗi bị đánh dấu offline


async def test_speech_all_offline_503(http, workers):
    workers.offline.update({"tts-a", "tts-b", "tts-q", "tts-nc"})
    r = await http.post("/v1/audio/speech", json={"model": "tts_a", "input": "Xin chào"})
    assert r.status_code == 503 and r.json()["error"]["code"] in ("engine_unavailable", "no_engine_online")


async def test_commercial_mode_blocks(http, monkeypatch):
    monkeypatch.setenv("VV_COMMERCIAL", "1")
    r = await http.post("/v1/audio/speech", json={"model": "tts_nc", "input": "Xin chào"})
    assert r.status_code == 403


# ---------------------------------------------------------------- hàng đợi + cancel (services)
async def test_priority_queue_order(workers):
    from app.config import load_registry
    eng = load_registry().get("tts_a")
    gate = services.gate_for(eng)
    await gate.acquire(services.PRIORITY_HTTP)          # giữ slot
    order = []

    async def waiter(name, prio):
        async with services._slot(eng, prio):
            order.append(name)

    ts = [asyncio.create_task(waiter("batch", services.PRIORITY_BATCH)),
          asyncio.create_task(waiter("http", services.PRIORITY_HTTP))]
    await asyncio.sleep(0.01)
    ts.append(asyncio.create_task(waiter("realtime", services.PRIORITY_REALTIME)))
    await asyncio.sleep(0.01)
    assert gate.waiting == 3
    gate.release()
    await asyncio.gather(*ts)
    assert order == ["realtime", "http", "batch"]
    assert gate.running == 0 and gate.waiting == 0


async def test_cancel_waiting_releases_slot(workers):
    from app.config import load_registry
    eng = load_registry().get("tts_a")
    gate = services.gate_for(eng)
    await gate.acquire(1)
    t = asyncio.create_task(gate.acquire(1))
    await asyncio.sleep(0.01)
    t.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t
    gate.release()
    assert gate.running == 0
    await gate.acquire(1)                                # slot vẫn cấp được sau khi huỷ
    gate.release()


async def test_tts_stream_aclose_cancels_producer(workers):
    gen = services.tts_stream(TEXT + " " + TEXT, model="tts_a")
    first = await anext(gen)
    assert first.engine == "tts_a" and first.sample_rate == 22050 and not first.cached
    await gen.aclose()
    await asyncio.sleep(0.05)
    assert services.gate_for(__import__("app.config", fromlist=["x"]).load_registry().get("tts_a")).running == 0
    done = [j for j in services.bus.jobs if j["kind"] == "tts"][-1]
    assert done["state"] in ("cancelled", "done")


# ---------------------------------------------------------------- transcriptions
def wav_file(seconds=1.0, sr=16000):
    return {"file": ("a.wav", make_wav(seconds, sr), "audio/wav")}


async def test_transcriptions_json_text_verbose(http, workers):
    r = await http.post("/v1/audio/transcriptions", files=wav_file(), data={"model": "stt_a"})
    assert r.status_code == 200 and r.json() == {"text": "Xin chào việt nam"}          # viết hoa đầu câu
    assert workers.calls["stt"][0]["engine"] == "fast"
    r = await http.post("/v1/audio/transcriptions", files=wav_file(), data={"model": "stt-accurate", "response_format": "text"})
    assert r.text == "Xin chào việt nam" and workers.calls["stt"][1]["engine"] == "acc"
    r = await http.post("/v1/audio/transcriptions", files=wav_file(2.0), data={"response_format": "verbose_json"})
    j = r.json()
    assert j["engine"] == "stt_a" and j["duration"] == pytest.approx(2.0, abs=0.01) and j["segments"][0]["text"] == j["text"]


async def test_transcriptions_input_is_16k_peak_normalized(workers):
    seen = {}

    def transcribe(req):
        seen["wav"] = req.content
        return httpx.Response(200, json={"text": "ok", "ms": 1, "audio_s": 1})

    workers.router.post("http://stt.test/transcribe").mock(side_effect=transcribe)
    res = await services.stt(np.full(22050, 0.01, dtype=np.float32), 22050, "stt_a")
    x, sr = audio.decode_wav(seen["wav"])
    assert sr == 16000 and abs(len(x) - 16000) <= 2 and np.max(np.abs(x)) == pytest.approx(0.7, abs=0.01)
    assert res.engine == "stt_a" and res.text == "Ok"


async def test_transcriptions_stream_short(http):
    r = await http.post("/v1/audio/transcriptions", files=wav_file(), data={"model": "stt_a", "stream": "true"})
    ev = parse_sse(r.text)
    assert [e for e, _ in ev] == ["transcript.text.delta", "transcript.text.done"]
    assert ev[0][1]["delta"] == "Xin chào việt nam" and ev[1][1]["text"] == "Xin chào việt nam"


async def test_transcriptions_stream_long_windows(http, workers, monkeypatch):
    from app import api_openai
    monkeypatch.setattr(api_openai, "_segments", lambda x: api_openai._windows(x))   # không phụ thuộc VAD
    r = await http.post("/v1/audio/transcriptions", files=wav_file(45.0), data={"model": "stt_a", "stream": "true"})
    ev = parse_sse(r.text)
    deltas = [d for e, d in ev if e == "transcript.text.delta"]
    assert len(deltas) == 1                      # đoạn thứ hai trùng hoàn toàn phần chồng → bị gộp bỏ; có ít nhất một delta
    assert len(workers.calls["stt"]) >= 3        # 45 s → 3 cửa sổ 20 s chồng 0,5 s
    assert ev[-1][0] == "transcript.text.done" and ev[-1][1]["usage"]["segments"] >= 3


def test_merge_overlap():
    from app.api_openai import merge_overlap
    assert merge_overlap("tôi đi học về nhà", "về nhà rồi ăn cơm") == "rồi ăn cơm"
    assert merge_overlap("tôi đi", "học bài") == "học bài"


async def test_transcriptions_errors(http):
    r = await http.post("/v1/audio/transcriptions", files={"file": ("a.wav", b"", "audio/wav")}, data={"model": "stt_a"})
    assert r.status_code == 400
    r = await http.post("/v1/audio/transcriptions", files=wav_file(), data={"model": "tts_a"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "model_kind_mismatch"
    r = await http.post("/v1/audio/transcriptions", files=wav_file(), data={"response_format": "srt"})
    assert r.status_code == 400


# ---------------------------------------------------------------- voices
async def test_voices_list(http, tmp_path):
    r = await http.get("/v1/voices", params={"model": "tts_a"})
    j = r.json()
    assert j["engine"] == "tts_a" and [v["id"] for v in j["voices"]] == ["a", "b"] and j["online"] is True
    assert j["data"][0]["source"] == "worker"


async def test_voices_clone_not_supported(http):
    r = await http.post("/v1/voices", data={"name": "x", "model": "tts_a", "consent": "true", "consent_by": "me"}, files=wav_file(5.0, 22050))
    assert r.status_code == 400 and r.json()["error"]["code"] == "clone_unsupported"


async def test_voices_clone_roundtrip(http, workers, tmp_path):
    posted = {}

    def create(req):
        posted["body"] = req.content
        return httpx.Response(200, json={"id": "giong-moi"})

    workers.router.post("http://tts-q.test/v1/voices").mock(side_effect=create)
    workers.router.get("http://tts-q.test/v1/voices").mock(return_value=httpx.Response(200, json={"voices": ["giong-moi", "kia"], "default": "kia"}))
    deleted = []
    workers.router.delete("http://tts-q.test/v1/voices/giong-moi").mock(side_effect=lambda r: deleted.append(1) or httpx.Response(200, json={}))

    # thiếu người đồng ý → 400
    r = await http.post("/v1/voices", data={"name": "Giọng mới", "model": "tts_q"}, files=wav_file(5.0, 22050))
    assert r.status_code == 400 and r.json()["error"]["code"] == "consent_required"
    r = await http.post("/v1/voices", data={"name": "Giọng mới", "model": "tts_q", "consent": "false"}, files=wav_file(5.0, 22050))
    assert r.status_code == 400 and r.json()["error"]["code"] == "consent_required"
    r = await http.post("/v1/voices", data={"name": "Giọng mới", "model": "tts_q", "consent_by": "Nguyễn Văn A"}, files=wav_file(5.0, 22050))
    assert r.status_code == 400 and r.json()["error"]["code"] == "consent_required"      # consent_by không thay cho consent=true

    r = await http.post("/v1/voices", data={"name": "Giọng mới", "model": "tts_q", "consent": "true", "consent_by": "Nguyễn Văn A, 30/11/2026"},
                        files=wav_file(5.0, 22050))
    assert r.status_code == 200 and r.json()["id"] == "giong-moi"
    assert b"Gi" in posted["body"] and b"RIFF" in posted["body"]       # đã chuyển tiếp wav mẫu tới worker
    db = json.loads((tmp_path / "voices" / "voices.json").read_text(encoding="utf-8"))["voices"]
    assert db[0]["id"] == "giong-moi" and db[0]["engine"] == "tts_q" and db[0]["consent"]["by"].startswith("Nguyễn")
    assert (tmp_path / "voices" / db[0]["file"]).exists()

    j = (await http.get("/v1/voices", params={"model": "tts_q"})).json()
    ids = {v["id"]: v for v in j["data"]}
    assert ids["giong-moi"]["cloned"] is True and ids["giong-moi"]["consent"]["by"].startswith("Nguyễn")
    assert j["default"] == "kia" and j["clone"] is True

    r = await http.delete("/v1/voices/giong-moi")
    assert r.status_code == 200 and r.json()["deleted"] is True and deleted
    assert json.loads((tmp_path / "voices" / "voices.json").read_text(encoding="utf-8"))["voices"] == []
    r = await http.delete("/v1/voices/giong-moi")
    assert r.status_code == 404


async def test_voices_clone_consent_true_default_engine(http, workers):
    workers.router.post("http://tts-q.test/v1/voices").mock(return_value=httpx.Response(200, json={"id": "v1"}))
    r = await http.post("/v1/voices", data={"name": "x", "consent": "true"}, files=wav_file(5.0, 22050))   # model mặc định = engine clone đầu tiên
    assert r.status_code == 200 and r.json()["engine"] == "tts_q"


async def test_voice_sample_too_short(http, workers):
    r = await http.post("/v1/voices", data={"name": "x", "model": "tts_q", "consent": "true", "consent_by": "me"}, files=wav_file(0.5, 22050))
    assert r.status_code == 400 and r.json()["error"]["code"] == "sample_too_short"


# ---------------------------------------------------------------- LLM stream
async def test_llm_stream_filters_think_and_adds_no_think(workers):
    sent = {}

    def chat(req):
        sent["body"] = json.loads(req.content)
        chunks = ["<thi", "nk>\nsuy nghĩ…</think", ">\n\nXin ", "chào ", "bạn."]
        body = "".join(f"data: {json.dumps({'choices': [{'delta': {'content': c}}]})}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})

    workers.router.post("http://llm.test/v1/chat/completions").mock(side_effect=chat)
    out = [d async for d in services.llm_stream([{"role": "user", "content": "Chào"}])]
    assert "".join(out) == "Xin chào bạn."
    b = sent["body"]
    assert b["model"] == "qwen3-test" and b["stream"] is True
    assert b["messages"][0] == {"role": "system", "content": "Trả lời ngắn."}
    assert b["messages"][-1]["content"].endswith("/no_think")


def test_think_filter_edge_cases():
    f = services._ThinkFilter()
    s = "".join(f.feed(c) for c in "<think>abc</think>Xin chào <think>x</think>bạn".replace("", "\x00").split("\x00") if c) + f.flush()
    assert s == "Xin chào bạn"
    g = services._ThinkFilter()
    assert g.feed("a < b ") + g.flush() == "a < b "                      # dấu < thường không bị nuốt


async def test_llm_unavailable_503(workers):
    workers.router.post("http://llm.test/v1/chat/completions").mock(side_effect=httpx.ConnectError("x"))
    with pytest.raises(services.GatewayError) as e:
        [d async for d in services.llm_stream([{"role": "user", "content": "hi"}])]
    assert e.value.status == 503


# ---------------------------------------------------------------- job events
async def test_job_events_emitted(http):
    q = services.bus.subscribe()
    await http.post("/v1/audio/speech", json={"model": "tts_a", "input": "Xin chào các bạn."})
    msgs = []
    while not q.empty():
        msgs.append(q.get_nowait())
    services.bus.unsubscribe(q)
    states = [json.loads(m.split("data: ", 1)[1])["state"] for m in msgs if m.startswith("event: job")]
    assert states[0] == "running" and states[-1] == "done"
    last = [j for j in services.bus.jobs if j["kind"] == "tts"][-1]
    assert last["audio_s"] > 0 and last["engine"] == "tts_a" and "ttfa_ms" in last
