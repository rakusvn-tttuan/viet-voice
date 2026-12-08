"""Lịch sử chuyển đổi, nhật ký thao tác, chế độ async và keepalive (Cloudflare 524)."""
import asyncio
import json
import time

import numpy as np

from app import api_openai, audio, history, services
from conftest import make_wav

TEXT = "Chào bạn, hôm nay trời đẹp. Mời bạn kiểm tra kết quả."


async def wait_done(http, hid, timeout=5.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = (await http.get(f"/v1/history/{hid}")).json()
        if r["status"] in history.FINAL:
            return r
        await asyncio.sleep(0.02)
    raise AssertionError(f"{hid} chưa xong: {r}")


async def test_sync_speech_recorded_and_audited(http):
    r = await http.post("/v1/audio/speech", json={"model": "tts_a", "input": TEXT},
                        headers={"cf-connecting-ip": "203.0.113.7", "user-agent": "pytest"})
    assert r.status_code == 200
    hid = r.headers["x-history-id"]
    rec = (await http.get(f"/v1/history/{hid}")).json()
    assert rec["status"] == "done" and rec["kind"] == "tts" and rec["engine"] == "tts_a" and rec["mode"] == "sync"
    assert rec["input_text"] == TEXT and rec["client"] == "203.0.113.7" and rec["audio_s"] > 0
    out = await http.get(rec["output_url"])
    assert out.status_code == 200 and out.content == r.content and out.headers["content-type"] == "audio/wav"
    assert (await http.get(rec["input_url"])).text == TEXT
    dl = await http.get(rec["output_url"] + "?download=true")
    assert "attachment" in dl.headers["content-disposition"]
    lst = (await http.get("/v1/history?kind=tts")).json()["data"]
    assert [x["id"] for x in lst] == [hid]
    au = (await http.get("/v1/audit")).json()["data"]
    assert au[0]["action"] == "tts" and au[0]["ref"] == hid and au[0]["status"] == 200
    assert au[0]["client"] == "203.0.113.7" and au[0]["ua"] == "pytest" and json.loads(au[0]["detail"])["chars"] == len(TEXT)


async def test_get_requests_not_audited(http):
    await http.get("/v1/models")
    await http.get("/v1/history")
    assert (await http.get("/v1/audit")).json()["data"] == []


async def test_async_speech(http):
    r = await http.post("/v1/audio/speech", json={"model": "tts_a", "input": TEXT, "async": True})
    assert r.status_code == 202
    j = r.json()
    assert j["status"] == "queued" and j["url"] == f"/v1/history/{j['id']}"
    rec = await wait_done(http, j["id"])
    assert rec["status"] == "done" and rec["mode"] == "async"
    wav = (await http.get(j["output_url"])).content
    x, sr = audio.decode_wav(wav)
    assert sr == 22050 and len(x) > 0


async def test_async_speech_progress(http):
    hid = history.store().create("tts", status="running")
    cb = api_openai._progress_to_history(hid)
    cb({"type": "plan", "total": 3, "segments": ["a", "b", "c"]})
    cb({"type": "segment", "index": 0, "total": 3, "state": "done"})
    cb({"type": "segment", "index": 1, "total": 3, "state": "running"})
    assert history.store().get(hid)["meta"]["progress"] == {"total": 3, "done": 1, "current": 1}
    assert api_openai._progress_to_history(None) is None


async def test_async_speech_error_recorded(http, workers):
    r = await http.post("/v1/audio/speech", json={"model": "tts_a", "input": TEXT, "voice": "bad", "async": True})
    rec = await wait_done(http, r.json()["id"])
    assert rec["status"] == "error" and "unknown voice" in rec["error"] and rec["output_url"] is None


async def test_async_with_stream_rejected(http):
    r = await http.post("/v1/audio/speech", json={"input": TEXT, "async": True, "stream_format": "sse"})
    assert r.status_code == 400


async def test_async_cancel(http, monkeypatch):
    async def slow(text, **kw):
        await asyncio.sleep(10)
    monkeypatch.setattr(services, "tts_full", slow)
    hid = (await http.post("/v1/audio/speech", json={"input": TEXT, "async": True})).json()["id"]
    await asyncio.sleep(0.05)
    r = await http.post(f"/v1/history/{hid}/cancel")
    assert r.json()["status"] == "cancelled"
    await asyncio.sleep(0.05)
    assert (await http.get(f"/v1/history/{hid}")).json()["status"] == "cancelled"
    assert (await http.get("/v1/audit?action=history.cancel")).json()["data"][0]["ref"] == hid


async def test_sse_speech_recorded(http):
    r = await http.post("/v1/audio/speech", json={"model": "tts_a", "input": TEXT, "stream_format": "sse"})
    assert r.status_code == 200
    hid = r.headers["x-history-id"]
    assert f'"history_id": "{hid}"' in r.text
    rec = (await http.get(f"/v1/history/{hid}")).json()
    assert rec["status"] == "done" and rec["mode"] == "sse" and rec["output_url"]


async def test_sse_speech_keepalive_while_waiting(http, monkeypatch):
    monkeypatch.setattr(api_openai, "KEEPALIVE_S", 0.05)

    async def slow_stream(text, **kw):
        await asyncio.sleep(0.25)
        yield services.AudioChunk(audio.to_pcm16(np.zeros(2205, dtype=np.float32)), 22050, "tts_a", text)
    monkeypatch.setattr(services, "tts_stream", slow_stream)
    r = await http.post("/v1/audio/speech", json={"input": TEXT, "stream_format": "sse"})
    assert r.status_code == 200
    assert r.text.count(": ka") >= 2 and "speech.audio.done" in r.text
    rec = (await http.get(f"/v1/history/{r.headers['x-history-id']}")).json()
    assert rec["status"] == "done" and rec["engine"] == "tts_a"


async def test_sse_speech_late_error_is_event(http, monkeypatch):
    monkeypatch.setattr(api_openai, "KEEPALIVE_S", 0.05)

    async def bad_stream(text, **kw):
        await asyncio.sleep(0.15)
        raise api_openai.GatewayError("engine x không phản hồi", 503, "engine_unavailable")
        yield  # không chạy tới: chỉ để hàm là async generator
    monkeypatch.setattr(services, "tts_stream", bad_stream)
    r = await http.post("/v1/audio/speech", json={"input": TEXT, "stream_format": "sse"})
    assert r.status_code == 200 and "event: error" in r.text
    rec = (await http.get(f"/v1/history/{r.headers['x-history-id']}")).json()
    assert rec["status"] == "error" and "không phản hồi" in rec["error"]


async def test_stt_sync_recorded_with_input_file(http):
    wav = make_wav(1.0, 16000)
    r = await http.post("/v1/audio/transcriptions", files={"file": ("a.wav", wav, "audio/wav")},
                        data={"model": "stt_a", "response_format": "verbose_json"})
    assert r.status_code == 200
    hid = r.json()["history_id"]
    rec = (await http.get(f"/v1/history/{hid}")).json()
    assert rec["status"] == "done" and rec["kind"] == "stt" and rec["output_text"] == r.json()["text"]
    assert (await http.get(rec["input_url"])).content == wav
    assert (await http.get(rec["output_url"])).text == r.json()["text"]


async def test_stt_async(http):
    r = await http.post("/v1/audio/transcriptions", files={"file": ("a.wav", make_wav(1.0, 16000), "audio/wav")},
                        data={"model": "stt_a", "async": "true"})
    assert r.status_code == 202
    rec = await wait_done(http, r.json()["id"])
    assert rec["status"] == "done" and rec["output_text"] == "Xin chào việt nam"


async def test_stt_json_keepalive_whitespace(http, monkeypatch):
    monkeypatch.setattr(api_openai, "KEEPALIVE_S", 0.05)

    async def slow_stt(x, sr, model=None, priority=1):
        await asyncio.sleep(0.25)
        return services.SttResult(text="Xin chào", engine="stt_a", ms=250, audio_s=1.0)
    monkeypatch.setattr(services, "stt", slow_stt)
    r = await http.post("/v1/audio/transcriptions", files={"file": ("a.wav", make_wav(1.0, 16000), "audio/wav")},
                        data={"response_format": "verbose_json"})
    assert r.status_code == 200 and r.text.startswith(" ")
    assert r.json()["text"] == "Xin chào" and r.json()["engine"] == "stt_a"


async def test_stt_sse_recorded(http):
    r = await http.post("/v1/audio/transcriptions", files={"file": ("a.wav", make_wav(1.0, 16000), "audio/wav")},
                        data={"model": "stt_a", "stream": "true"})
    rec = (await http.get(f"/v1/history/{r.headers['x-history-id']}")).json()
    assert rec["status"] == "done" and rec["mode"] == "sse" and rec["output_text"]


async def test_delete_removes_files(http):
    hid = (await http.post("/v1/audio/speech", json={"input": TEXT})).headers["x-history-id"]
    d = history.store().dir_of(hid)
    assert d.exists()
    assert (await http.delete(f"/v1/history/{hid}")).json()["deleted"] is True
    assert not d.exists()
    assert (await http.get(f"/v1/history/{hid}")).status_code == 404
    assert (await http.get(f"/v1/history/{hid}/output")).status_code == 404


async def test_history_disabled(http, monkeypatch):
    monkeypatch.setenv("VV_HISTORY", "0")
    r = await http.post("/v1/audio/speech", json={"input": TEXT})
    assert r.status_code == 200 and "x-history-id" not in r.headers
    assert (await http.post("/v1/audio/speech", json={"input": TEXT, "async": True})).status_code == 400
    assert (await http.get("/v1/history")).json()["data"] == []
    assert (await http.get("/v1/audit")).json()["data"][0]["action"] == "tts"     # nhật ký thao tác vẫn ghi


async def test_search_and_paging(http):
    for t in ("Một câu thử.", "Hai câu khác.", "Ba câu thử nữa."):
        await http.post("/v1/audio/speech", json={"input": t})
    assert len((await http.get("/v1/history?q=thử")).json()["data"]) == 2
    p1 = (await http.get("/v1/history?limit=2")).json()
    assert len(p1["data"]) == 2 and p1["next_before"]
    p2 = (await http.get(f"/v1/history?limit=2&before={p1['next_before']}")).json()
    assert len(p2["data"]) == 1


def test_purge_and_restart_marks_running(tmp_path):
    st = history.Store(tmp_path)
    old = st.create("tts", status="done")
    st.put_file(old, "output.txt", "x")
    st.db.execute("UPDATE history SET ts=? WHERE id=?", (time.time() - 40 * 86400, old))
    running = st.create("tts", status="running")
    assert st.purge(30) == 1 and st.get(old) is None and not st.dir_of(old).exists()
    st.close()
    st2 = history.Store(tmp_path)          # khởi động lại: lượt đang chạy thành lỗi
    assert st2.get(running)["status"] == "error"
    st2.close()


def test_path_escape_rejected(tmp_path):
    st = history.Store(tmp_path)
    (tmp_path / "viet-voice.db").exists()
    assert st.path("../../etc/passwd") is None and st.path("viet-voice.db") is None
    st.close()
