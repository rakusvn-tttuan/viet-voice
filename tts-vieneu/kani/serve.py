"""Server OpenAI-compatible toi thieu cho kani-tts-370m-vie (CPU). Cong mac dinh 8605, bind 127.0.0.1.
POST /v1/audio/speech {"input","voice","response_format":"wav"} -> audio/wav (22.05 kHz)
GET /v1/voices, GET /health. Mot yeu cau tai mot thoi diem (model nap 1 lan)."""
import stubs  # noqa: F401  (stub texterrors/pyannote cua NeMo)
import io, os, sys, threading, time
import numpy as np, soundfile as sf, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "repo"))
torch.set_num_threads(int(os.environ.get("NT", "8")))
if os.environ.get("KANI_FP32", "1") == "1":  # bf16 tren CPU cham gap ~3 lan
    import transformers as _t
    _orig = _t.AutoModelForCausalLM.from_pretrained
    _t.AutoModelForCausalLM.from_pretrained = classmethod(lambda cls, *a, **k: _orig(*a, **{**k, "dtype": torch.float32}))
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel
from kani_vie.tts_core import Config, KaniModel, NemoAudioPlayer
from utils.normalize_text import VietnameseTTSNormalizer

VOICES = {"nam-mien-bac": "Nam miền Bắc", "nu-mien-bac": "Nữ miền Bắc",
          "nam-mien-nam": "Nam miền Nam", "nu-mien-nam": "Nữ miền Nam"}
ALIAS = {"alloy": "nam-mien-bac", "default": "nam-mien-bac"}
SR = 22050
cfg = Config(device_map="cpu"); player = NemoAudioPlayer(cfg); kani = KaniModel(cfg, player)
norm = VietnameseTTSNormalizer(); lock = threading.Lock()
app = FastAPI(title="kani-tts-370m-vie")


class Req(BaseModel):
    input: str
    voice: str | None = None
    model: str | None = None
    response_format: str = "wav"
    speed: float | None = None


@app.get("/health")
def health():
    return {"status": "ok", "model": cfg.model_name, "sample_rate": SR}


@app.get("/v1/voices")
def voices():
    return {"voices": [{"id": k, "name": v} for k, v in VOICES.items()], "default": "nam-mien-bac"}


@app.post("/v1/audio/speech")
def speech(r: Req):
    if r.response_format != "wav":
        raise HTTPException(400, "chi ho tro response_format=wav")
    v = ALIAS.get((r.voice or "default").lower(), (r.voice or "nam-mien-bac").lower())
    if v not in VOICES:
        raise HTTPException(400, f"voice khong hop le: {r.voice}; dung mot trong {list(VOICES)}")
    t = time.time()
    with lock:
        audio, _ = kani.run_model(norm.normalize(r.input), speaker_id=v)
    a = np.asarray(audio, dtype=np.float32)
    buf = io.BytesIO(); sf.write(buf, a, SR, format="WAV", subtype="PCM_16")
    print(f"[serve] voice={v} chars={len(r.input)} audio={len(a)/SR:.2f}s synth={time.time()-t:.1f}s", flush=True)
    return Response(buf.getvalue(), media_type="audio/wav", headers={"X-Audio-Seconds": f"{len(a)/SR:.2f}"})


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8605")), log_level="info")
