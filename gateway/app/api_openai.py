"""API công khai tương thích OpenAI: /v1/models, /v1/audio/speech, /v1/audio/transcriptions, /v1/voices."""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import AsyncIterator

import httpx
import numpy as np
from fastapi import APIRouter, File, Form, Query, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from . import audio, services
from .config import VOICES_DIR, load_registry
from .errors import GatewayError
from .registry import ALIASES, Engine

log = logging.getLogger("vv.api")
router = APIRouter()

MAX_INPUT_CHARS = 20000
LONG_AUDIO_S = 12.0          # dài hơn: cắt theo VAD khi stream
WINDOW_S, OVERLAP_S = 20.0, 0.5


# ---------------------------------------------------------------- /v1/models
@router.get("/v1/models")
async def list_models():
    reg = load_registry()
    online = await asyncio.gather(*[reg.ahealth(e) for e in reg.engines])
    now = int(time.time())
    data = []
    for e, ok in zip(reg.engines, online):
        data.append({"id": e.id, "object": "model", "created": now, "owned_by": "viet-voice",
                     "metadata": {**e.manifest(), "online": ok}})
    for alias, (kind, _tag) in ALIASES.items():
        try:
            target = reg.resolve(alias, kind)
        except GatewayError:
            target = None
        data.append({"id": alias, "object": "model", "created": now, "owned_by": "viet-voice",
                     "metadata": {"alias": True, "kind": kind, "resolves_to": target.id if target else None}})
    return {"object": "list", "data": data}


# ---------------------------------------------------------------- /v1/audio/speech
class SpeechRequest(BaseModel):
    model: str | None = None
    input: str
    voice: str | None = None
    response_format: str = "wav"
    speed: float = Field(1.0, ge=0.25, le=4.0)
    stream_format: str | None = None
    normalize: bool = True
    instructions: str | None = None      # nhận cho tương thích OpenAI, bỏ qua


def _sse(event: str, data: dict) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


def _speech_headers(engine: str, sr: int, extra: dict | None = None) -> dict:
    h = {"X-Engine": engine, "X-Sample-Rate": str(sr), "Cache-Control": "no-store",
         "Access-Control-Expose-Headers": "X-Engine, X-Sample-Rate, X-Audio-Seconds, X-TTFA-Ms, X-RTF, X-Cached"}
    h.update({k: str(v) for k, v in (extra or {}).items() if v is not None})
    return h


@router.post("/v1/audio/speech")
async def speech(req: SpeechRequest):
    text = (req.input or "").strip()
    if not text:
        raise GatewayError("'input' là bắt buộc", 400, "empty_input")
    if len(text) > MAX_INPUT_CHARS:
        raise GatewayError(f"'input' dài quá {MAX_INPUT_CHARS} ký tự", 400, "input_too_long")
    fmt = (req.response_format or "wav").lower()
    if fmt not in ("wav", "pcm"):
        raise GatewayError("response_format chỉ hỗ trợ wav | pcm", 400, "unsupported_format")
    sf = (req.stream_format or "").lower() or None
    if sf not in (None, "audio", "sse"):
        raise GatewayError("stream_format chỉ hỗ trợ audio | sse", 400, "unsupported_stream_format")
    kw = dict(model=req.model, voice=req.voice, speed=req.speed, normalize=req.normalize)

    if sf is None:
        wav, meta = await services.tts_full(text, **kw)
        headers = _speech_headers(meta["engine"], meta["sample_rate"], {
            "X-Audio-Seconds": meta["audio_s"], "X-TTFA-Ms": meta["ttfa_ms"], "X-RTF": meta["rtf"],
            "X-Cached": int(meta["cached"])})
        if fmt == "pcm":
            return Response(wav[44:], media_type="audio/pcm", headers=headers)
        return Response(wav, media_type="audio/wav", headers=headers)

    gen = services.tts_stream(text, **kw)
    try:                                   # lấy chunk đầu trước để lỗi (engine tắt, giọng sai…) trả đúng mã HTTP
        first = await anext(gen)
    except StopAsyncIteration:
        first = None
    except BaseException:
        await gen.aclose()
        raise
    if first is None:
        await gen.aclose()
        raise GatewayError("không tạo được audio", 502, "engine_error", "server_error")
    sr = first.sample_rate
    headers = _speech_headers(first.engine, sr)

    async def chunks() -> AsyncIterator:
        yield first
        async for ch in gen:
            yield ch

    def pcm_of(ch) -> bytes:
        if ch.sample_rate == sr:
            return ch.pcm
        return audio.to_pcm16(audio.resample(audio.from_pcm16(ch.pcm), ch.sample_rate, sr))

    if sf == "audio":
        async def body_audio():
            try:
                if fmt == "wav":
                    yield audio.wav_stream_header(sr)
                async for ch in chunks():
                    yield pcm_of(ch)
            finally:
                await gen.aclose()
        return StreamingResponse(body_audio(), media_type="audio/wav" if fmt == "wav" else "audio/pcm", headers=headers)

    async def body_sse():
        t0, n, total = time.perf_counter(), 0, 0.0
        engine = first.engine
        try:
            async for ch in chunks():
                pcm = pcm_of(ch)
                total += audio.duration_s(pcm, sr)
                engine = ch.engine
                yield _sse("speech.audio.delta", {
                    "type": "speech.audio.delta", "audio": base64.b64encode(pcm).decode(),
                    "sample_rate": sr, "engine": ch.engine, "text": ch.text, "cached": ch.cached, "index": n})
                n += 1
            yield _sse("speech.audio.done", {"type": "speech.audio.done", "usage": {
                "input_tokens": len(text), "output_tokens": int(total * 50), "total_tokens": len(text) + int(total * 50),
                "audio_seconds": round(total, 3), "chunks": n, "engine": engine, "sample_rate": sr,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000)}})
        except GatewayError as e:
            yield _sse("error", e.body())
        finally:
            await gen.aclose()

    return StreamingResponse(body_sse(), media_type="text/event-stream",
                             headers={**headers, "X-Accel-Buffering": "no"})


# ---------------------------------------------------------------- /v1/audio/transcriptions
async def _decode_any(data: bytes) -> tuple[np.ndarray, int]:
    if data[:4] == b"RIFF":
        try:
            return audio.decode_wav(data)
        except ValueError:
            pass
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise GatewayError("chỉ đọc được WAV (không tìm thấy ffmpeg để giải mã định dạng khác)", 400, "unsupported_audio")
    proc = await asyncio.create_subprocess_exec(
        ffmpeg, "-v", "error", "-i", "pipe:0", "-f", "wav", "-ac", "1", "-ar", "16000", "pipe:1",
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    out, err = await proc.communicate(data)
    if proc.returncode != 0 or not out:
        raise GatewayError(f"không giải mã được audio: {err.decode('utf-8', 'replace')[:200]}", 400, "unsupported_audio")
    return audio.decode_wav(out)


def _segments(x: np.ndarray) -> list[np.ndarray]:
    """Cắt audio 16 kHz dài thành các đoạn: theo VAD nếu có app.vad, ngược lại cửa sổ 20 s chồng 0,5 s."""
    sr = 16000
    segs: list[np.ndarray] = []
    try:
        from .vad import Vad            # import lười: agent realtime viết module này
        vad = Vad(sr)
        step = sr
        for i in range(0, len(x), step):
            for ev in vad.feed(x[i:i + step]):
                if ev[0] == "end" and ev[2] is not None:
                    segs.append(ev[2])
        tail = vad.current_segment()
        if tail is not None and len(tail) > sr * 0.25:
            segs.append(tail)
    except Exception as e:             # noqa: BLE001
        log.info("VAD không dùng được (%s) → cắt cửa sổ", e)
        segs = []
    out: list[np.ndarray] = []
    maxlen = int(WINDOW_S * sr)
    for s in segs:                      # đoạn VAD quá dài vẫn cắt cửa sổ
        if len(s) <= maxlen:
            out.append(s)
        else:
            out.extend(_windows(s))
    return out or _windows(x)


def _windows(x: np.ndarray) -> list[np.ndarray]:
    sr = 16000
    w, o = int(WINDOW_S * sr), int(OVERLAP_S * sr)
    if len(x) <= w:
        return [x]
    return [x[i:i + w] for i in range(0, len(x) - o, w - o)]


def merge_overlap(prev: str, nxt: str, max_words: int = 4) -> str:
    """Bỏ phần từ trùng giữa đuôi `prev` và đầu `nxt` (cửa sổ chồng)."""
    a, b = prev.split(), nxt.split()
    for k in range(min(max_words, len(a), len(b)), 0, -1):
        if [w.lower().strip(".,!?") for w in a[-k:]] == [w.lower().strip(".,!?") for w in b[:k]]:
            return " ".join(b[k:])
    return nxt


async def _llm_punctuate(text: str) -> str:
    """postprocess=llm: thêm dấu câu bằng LLM; lỗi thì trả nguyên văn."""
    if not text.strip():
        return text
    msgs = [{"role": "system", "content": "Thêm dấu câu và viết hoa đúng cho đoạn tiếng Việt sau. Chỉ trả về đoạn văn đã sửa, giữ nguyên từ ngữ."},
            {"role": "user", "content": text}]
    try:
        out = "".join([d async for d in services.llm_stream(msgs, max_tokens=int(len(text) / 2) + 64)]).strip()
    except Exception as e:             # noqa: BLE001
        log.info("postprocess=llm bỏ qua: %s", e)
        return text
    return out or text


@router.post("/v1/audio/transcriptions")
async def transcriptions(file: UploadFile = File(...), model: str | None = Form(None), language: str | None = Form(None),
                         response_format: str = Form("json"), stream: str | None = Form(None),
                         postprocess: str | None = Form(None), prompt: str | None = Form(None),
                         temperature: float | None = Form(None)):
    fmt = response_format.lower()
    if fmt not in ("json", "text", "verbose_json"):
        raise GatewayError("response_format chỉ hỗ trợ json | text | verbose_json", 400, "unsupported_format")
    data = await file.read()
    if not data:
        raise GatewayError("file rỗng", 400, "empty_file")
    x, sr = await _decode_any(data)
    x16 = audio.resample(x, sr, 16000)
    dur = len(x16) / 16000
    want_stream = (stream or "").lower() in ("1", "true", "yes", "on")

    if not want_stream:
        res = await services.stt(x16, 16000, model)
        text = await _llm_punctuate(res.text) if postprocess == "llm" else res.text
        if fmt == "text":
            return PlainTextResponse(text, headers={"X-Engine": res.engine})
        body: dict = {"text": text}
        if fmt == "verbose_json":
            body.update(task="transcribe", language=language or "vi", duration=round(dur, 3), engine=res.engine,
                        ms=round(res.ms), rtf=round(res.ms / 1000 / dur, 3) if dur else None,
                        segments=[{"id": 0, "start": 0.0, "end": round(dur, 3), "text": text}])
        return JSONResponse(body, headers={"X-Engine": res.engine})

    engine = await asyncio.to_thread(load_registry().resolve, model, "stt")   # lỗi model trả đúng mã HTTP trước khi stream

    async def body_sse():
        full = ""
        try:
            segs = [x16] if dur <= LONG_AUDIO_S else _segments(x16)
            for seg in segs:
                res = await services.stt(seg, 16000, engine.id)
                piece = merge_overlap(full, res.text) if full else res.text
                if not piece:
                    continue
                if full and not full.rstrip().endswith((".", "!", "?")):    # nối đoạn VAD giữa câu: không viết hoa đầu đoạn
                    piece = piece[0].lower() + piece[1:]
                delta = (" " if full else "") + piece
                full += delta
                yield _sse("transcript.text.delta", {"type": "transcript.text.delta", "delta": delta, "engine": res.engine})
            if postprocess == "llm":
                full = await _llm_punctuate(full)
            yield _sse("transcript.text.done", {"type": "transcript.text.done", "text": full,
                                                "usage": {"audio_seconds": round(dur, 3), "segments": len(segs)}})
        except GatewayError as e:
            yield _sse("error", e.body())

    return StreamingResponse(body_sse(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})


# ---------------------------------------------------------------- /v1/voices
_voices_lock = threading.Lock()


def _db_path():
    return VOICES_DIR / "voices.json"


def load_voice_db() -> list[dict]:
    try:
        return json.loads(_db_path().read_text(encoding="utf-8")).get("voices", [])
    except (OSError, ValueError):
        return []


def _save_voice_db(rows: list[dict]) -> None:
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    tmp = _db_path().with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"voices": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, _db_path())


def normalize_voices(j) -> tuple[list[dict], str | None]:
    """Các dạng /v1/voices của worker → ([{id, label}], default)."""
    lst = j if isinstance(j, list) else (j.get("data") or j.get("voices") or []) if isinstance(j, dict) else []
    out = []
    for v in lst:
        if isinstance(v, str):
            out.append({"id": v, "label": v})
        elif isinstance(v, dict):
            vid = v.get("id") or v.get("name")
            if vid:
                out.append({"id": str(vid), "label": " — ".join(str(p) for p in (v.get("name") or vid, v.get("description")) if p)})
    d = None if isinstance(j, list) or not isinstance(j, dict) else j.get("default")
    if isinstance(d, dict):
        d = d.get("id") or d.get("name")
    return out, (str(d) if d else None)


async def fetch_worker_voices(engine: Engine) -> tuple[list[dict], str | None, bool]:
    try:
        r = await services.client().get(engine.url.rstrip("/") + "/v1/voices", timeout=5.0)
    except httpx.HTTPError:
        return [], None, False
    if r.status_code != 200:
        return [], None, True
    try:
        voices, default = normalize_voices(r.json())
    except ValueError:
        return [], None, True
    return voices, default, True


@router.get("/v1/voices")
async def list_voices(model: str | None = Query(None)):
    reg = load_registry()
    if model:
        engine = reg.get(model) if model in reg.by_id else reg.resolve(model, "tts")
    else:
        engine = reg.resolve(None, "tts")
    voices, default, online = await fetch_worker_voices(engine)
    ids = {v["id"] for v in voices}
    lib = [v for v in load_voice_db() if v.get("engine") == engine.id]
    data = [{"id": v["id"], "name": v["label"], "label": v["label"], "engine": engine.id, "source": "worker"} for v in voices]
    for v in lib:
        if v["id"] in ids:                # worker đã liệt kê: bổ sung thông tin đồng ý
            for d in data:
                if d["id"] == v["id"]:
                    d.update(source="library", cloned=True, consent=v.get("consent"), created=v.get("created"))
        else:
            data.append({"id": v["id"], "name": v.get("name", v["id"]), "label": v.get("name", v["id"]), "engine": engine.id,
                         "source": "library", "cloned": True, "consent": v.get("consent"), "created": v.get("created")})
    return {"object": "list", "engine": engine.id, "online": online, "default": default,
            "voices": [{"id": d["id"], "label": d["label"]} for d in data], "data": data, "clone": engine.clone}


@router.post("/v1/voices")
async def create_voice(name: str = Form(...), file: UploadFile = File(...), model: str | None = Form(None),
                       consent: str | None = Form(None), consent_by: str | None = Form(None),
                       license: str | None = Form(None)):
    reg = load_registry()
    engine = reg.get(model) if model else next((e for e in reg.of_kind("tts") if e.clone), None)
    if engine is None:
        raise GatewayError("không có engine nào hỗ trợ clone giọng", 400, "clone_unsupported")
    if engine.kind != "tts" or not engine.clone:
        raise GatewayError(f"engine '{engine.id}' không hỗ trợ clone giọng (clone: false)", 400, "clone_unsupported")
    if (consent or "").strip().lower() not in ("true", "1", "yes", "on"):
        raise GatewayError("cần consent=true (người chủ giọng đồng ý cho clone); consent_by chỉ là thông tin lưu kèm",
                           400, "consent_required")
    who = (consent_by or "").strip() or "(không ghi tên)"
    wav = await file.read()
    try:
        x, sr = audio.decode_wav(wav)
    except ValueError as e:
        raise GatewayError(f"file mẫu phải là WAV: {e}", 400, "unsupported_audio") from e
    secs = len(x) / sr
    if secs < 1.5:
        raise GatewayError(f"mẫu giọng quá ngắn ({secs:.1f} s); cần ≥ 3 s", 400, "sample_too_short")
    try:
        r = await services.client().post(engine.url.rstrip("/") + "/v1/voices", data={"name": name},
                                         files={"file": (file.filename or "sample.wav", wav, "audio/wav")}, timeout=300.0)
    except httpx.HTTPError as e:
        reg.mark_down(engine)
        raise GatewayError(f"engine {engine.id} không phản hồi ({type(e).__name__})", 503, "engine_unavailable", "server_error") from e
    if r.status_code != 200:
        raise services._worker_error(engine, r.status_code, r.content)
    try:
        wid = str(r.json().get("id") or r.json().get("name") or name)
    except ValueError:
        wid = name
    safe = re.sub(r"[^\w.-]+", "_", wid)
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    (VOICES_DIR / f"{engine.id}__{safe}.wav").write_bytes(wav)
    rec = {"id": wid, "engine": engine.id, "name": name, "file": f"{engine.id}__{safe}.wav",
           "consent": {"by": who}, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "license": license or engine.license, "seconds": round(secs, 2)}
    with _voices_lock:
        rows = [v for v in load_voice_db() if not (v["id"] == wid and v["engine"] == engine.id)] + [rec]
        _save_voice_db(rows)
    return {"id": wid, "engine": engine.id, "name": name, "object": "voice"}


@router.delete("/v1/voices/{voice_id}")
async def delete_voice(voice_id: str, model: str | None = Query(None)):
    with _voices_lock:
        rows = load_voice_db()
        hit = [v for v in rows if v["id"] == voice_id and (model is None or v["engine"] == model)]
        if not hit:
            raise GatewayError(f"không có giọng '{voice_id}' trong thư viện", 404, "voice_not_found")
        _save_voice_db([v for v in rows if v not in hit])
    reg = load_registry()
    for v in hit:
        if v.get("file"):
            (VOICES_DIR / v["file"]).unlink(missing_ok=True)
        eng = reg.by_id.get(v["engine"])
        if eng:                            # xoá bên worker nếu nó hỗ trợ (bỏ qua lỗi)
            try:
                await services.client().delete(eng.url.rstrip("/") + f"/v1/voices/{voice_id}", timeout=10.0)
            except httpx.HTTPError:
                pass
    return {"id": voice_id, "object": "voice", "deleted": True}
