"""Server OpenAI-compatible tối thiểu cho VietVoice-TTS (ONNX CPU). RTF ~8-35 -> KHÔNG realtime."""
import io, os, time
import vv_patch
import numpy as np, soundfile as sf, uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, PlainTextResponse
from pydantic import BaseModel
from typing import Optional
from vietvoicetts import TTSApi, ModelConfig

SR = 24000
cfg = ModelConfig(model_cache_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache"),
                  intra_op_num_threads=int(os.environ.get("THREADS", "8")),
                  nfe_step=int(os.environ.get("NFE", "8")))
t = time.time()
api = TTSApi(cfg)
api.engine
print(f"model loaded in {time.time()-t:.1f}s (nfe={cfg.nfe_step})", flush=True)

# Tên giọng = "<gender>-<area>-<group>[-<emotion>]", ví dụ female-northern-news; thiếu phần nào dùng mặc định.
GENDER = ["male", "female"]
AREA = ["northern", "central", "southern"]
GROUP = ["news", "story", "audiobook", "interview", "review"]
EMOTION = ["neutral", "serious", "monotone", "sad", "surprised", "happy", "angry"]
PRESETS = ["female-northern-news", "female-southern-news", "female-central-news", "male-northern-news",
           "male-southern-story", "male-southern-audiobook", "male-southern-interview"]


def parse(v):
    kw = {}
    for p in (v or PRESETS[0]).split("-"):
        if p in GENDER: kw["gender"] = p
        elif p in AREA: kw["area"] = p
        elif p in GROUP: kw["group"] = p
        elif p in EMOTION: kw["emotion"] = p
        else: raise HTTPException(400, f"phần giọng không hợp lệ: {p!r}; xem GET /v1/voices")
    return kw


app = FastAPI(title="VietVoice-TTS OpenAI-compatible")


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
    return {"voices": PRESETS, "format": "<gender>-<area>-<group>[-<emotion>]", "gender": GENDER,
            "area": AREA, "group": GROUP, "default": PRESETS[0], "sample_rate": SR}


@app.post("/v1/audio/speech")
def speech(r: Req):
    kw = parse(r.voice)
    if r.response_format not in (None, "wav"):
        raise HTTPException(400, "chỉ hỗ trợ wav")
    a, _ = api.synthesize(r.input, **kw)
    a = np.asarray(a).squeeze()
    buf = io.BytesIO()
    sf.write(buf, a, SR, format="WAV", subtype="PCM_16")
    return Response(buf.getvalue(), media_type="audio/wav")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8602, log_level="info")
