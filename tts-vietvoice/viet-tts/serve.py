"""Server OpenAI-compatible tối thiểu cho viet-tts (chạy trong container Linux, xem run-server.sh)."""
import io, os, sys, threading, time
sys.path.insert(0, "/work/repo")
import torch, soundfile as sf, uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, PlainTextResponse
from pydantic import BaseModel
from typing import Optional
torch.set_num_threads(int(os.environ.get("THREADS", "8")))
from viettts.tts import TTS
from viettts.utils.file_utils import load_prompt_speech_from_file, load_voices

SR = 22050
VOICES = load_voices("/work/repo/samples")
DEFAULT = os.environ.get("VOICE", "cdteam")
t = time.time()
tts = TTS(model_dir="/work/models")
print(f"model loaded in {time.time()-t:.1f}s", flush=True)
_cache, lock = {}, threading.Lock()


def prompt(name):
    if name not in _cache:
        _cache[name] = load_prompt_speech_from_file(VOICES[name])
    return _cache[name]


app = FastAPI(title="viet-tts OpenAI-compatible")


class Req(BaseModel):
    input: str
    voice: Optional[str] = None
    model: Optional[str] = None
    response_format: Optional[str] = "wav"
    speed: Optional[float] = 1.0


@app.get("/health", response_class=PlainTextResponse)
def health():
    return "ok"


@app.get("/v1/voices")
def voices():
    return {"voices": list(VOICES), "default": DEFAULT, "sample_rate": SR}


@app.post("/v1/audio/speech")
def speech(r: Req):
    name = r.voice or DEFAULT
    if name.isdigit() and int(name) < len(VOICES):
        name = list(VOICES)[int(name)]
    if name not in VOICES:
        raise HTTPException(400, f"unknown voice {name!r}; GET /v1/voices")
    if r.response_format not in (None, "wav"):
        raise HTTPException(400, "chỉ hỗ trợ wav")
    with lock:
        w = tts.tts_to_wav(r.input, prompt(name), r.speed or 1.0)
    buf = io.BytesIO()
    sf.write(buf, w, SR, format="WAV", subtype="PCM_16")
    return Response(buf.getvalue(), media_type="audio/wav")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8603, log_level="info")
