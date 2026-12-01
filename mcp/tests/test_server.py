import asyncio
import json

import httpx
import respx

import server

G = server.GATEWAY


def run(c):
    return asyncio.run(c)


def test_speak_saves_wav_no_play(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "CACHE_DIR", tmp_path)
    with respx.mock:
        route = respx.post(f"{G}/v1/audio/speech").respond(200, content=b"RIFFxxxx")
        out = run(server.speak("xin chào", voice="v1", play=False))
    body = json.loads(route.calls[0].request.content)
    assert body["model"] == "tts-fast" and body["voice"] == "v1" and body["input"] == "xin chào"
    wav = next(tmp_path.glob("*.wav"))
    assert wav.read_bytes() == b"RIFFxxxx" and "không phát" in out


def test_speak_play_called(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "CACHE_DIR", tmp_path)
    played = []
    monkeypatch.setattr(server, "_play", lambda p: played.append(p))
    with respx.mock:
        respx.post(f"{G}/v1/audio/speech").respond(200, content=b"RIFF")
        out = run(server.speak("a"))
    assert len(played) == 1 and "đang phát" in out


def test_gateway_down_message(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "CACHE_DIR", tmp_path)
    with respx.mock:
        respx.post(f"{G}/v1/audio/speech").mock(side_effect=httpx.ConnectError("x"))
        out = run(server.speak("a", play=False))
    assert "uvicorn app.main:app --port 8700" in out


def test_gateway_error_openai_format():
    with respx.mock:
        respx.get(f"{G}/v1/models").respond(
            500, json={"error": {"message": "boom", "type": "x", "code": "y"}}
        )
        out = run(server.list_engines())
    assert "500" in out and "boom" in out


def test_transcribe(tmp_path):
    f = tmp_path / "a.wav"
    f.write_bytes(b"RIFF")
    with respx.mock:
        route = respx.post(f"{G}/v1/audio/transcriptions").respond(200, json={"text": "xin chào"})
        out = run(server.transcribe(str(f)))
    assert out.startswith("xin chào") and b"stt-fast" in route.calls[0].request.content


def test_transcribe_missing_file():
    assert "không thấy file" in run(server.transcribe("Z:/nope.wav"))


def test_list_engines_and_voices():
    with respx.mock:
        respx.get(f"{G}/v1/models").respond(200, json={"data": [{"id": "tts-fast"}, {"id": "stt-fast"}]})
        respx.get(f"{G}/v1/voices", params={"model": "vieneu"}).respond(
            200, json={"data": [{"id": "v1", "engine": "vieneu", "name": "An"}]}
        )
        e = run(server.list_engines())
        v = run(server.list_voices("vieneu"))
    assert "tts-fast" in e and "stt-fast" in e
    assert "v1" in v and "An" in v


def test_clone_requires_consent(tmp_path):
    f = tmp_path / "a.wav"
    f.write_bytes(b"RIFF")
    with respx.mock:
        route = respx.post(f"{G}/v1/voices").respond(200, json={"id": "x"})
        out = run(server.clone_voice("n", str(f), consent=False))
        assert "TỪ CHỐI" in out and not route.called
        out = run(server.clone_voice("n", str(f), consent=True))
    assert "id=x" in out and route.called


def test_tools_registered():
    names = {t.name for t in run(server.mcp.list_tools())}
    assert names == {"speak", "transcribe", "list_voices", "list_engines", "clone_voice"}
