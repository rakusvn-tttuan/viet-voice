"""API công khai tương thích OpenAI: /v1/models, /v1/audio/speech, /v1/audio/transcriptions, /v1/voices."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import AsyncIterator, Awaitable, Callable

import httpx
import numpy as np
from fastapi import APIRouter, File, Form, Query, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from . import audio, history, services
from .api_history import accepted, spawn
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


# ---------------------------------------------------------------- lịch sử + keepalive (Cloudflare)
# Cloudflare (tunnel/proxy) cắt request khi origin im lặng ~100 s (lỗi 524). Response dài giữ kết nối bằng byte rỗng:
# SSE gửi comment ": ka", JSON gửi khoảng trắng đầu body (JSON hợp lệ). Request rất dài nên dùng async=true.
KEEPALIVE_S = float(os.environ.get("VV_KEEPALIVE_S", "15"))
_PENDING = object()


def _truthy(v) -> bool:
    return v is True or str(v or "").strip().lower() in ("1", "true", "yes", "on")


def _new_record(kind: str, request: Request, detail: dict, **fields) -> str | None:
    """Tạo bản ghi lịch sử (None khi VV_HISTORY=0) và gắn vào nhật ký thao tác."""
    hid = None
    if history.enabled():
        peer = (request.client.host, request.client.port) if request.client else None
        hid = history.store().create(kind, client=history.client_of(request.headers, peer), **fields)
    request.state.audit = {"ref": hid, "detail": detail}
    return hid


async def _recorded(hid: str | None, work: Callable[[], Awaitable]):
    """Chạy work() và ghi lỗi/huỷ vào bản ghi `hid` (work tự ghi khi xong)."""
    if hid is None:
        return await work()
    st, t0 = history.store(), time.perf_counter()
    st.update(hid, status="running")
    ms = lambda: round((time.perf_counter() - t0) * 1000)   # noqa: E731
    try:
        return await work()
    except asyncio.CancelledError:
        if (st.get(hid) or {}).get("status") != "cancelled":
            st.update(hid, status="cancelled", ms=ms())
        raise
    except GatewayError as e:
        st.update(hid, status="error", error=e.message, ms=ms())
        raise
    except Exception as e:
        st.update(hid, status="error", error=f"{type(e).__name__}: {e}"[:500], ms=ms())
        raise


class _Pump:
    """Đọc một async generator trong task riêng để chờ có hạn mà không làm hỏng generator."""

    def __init__(self, agen) -> None:
        self.agen, self.q = agen, asyncio.Queue(maxsize=4)
        self.task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        try:
            async for x in self.agen:
                await self.q.put((0, x))
            await self.q.put((1, None))
        except asyncio.CancelledError:
            raise
        except BaseException as e:      # noqa: BLE001 - chuyển cho người đọc
            await self.q.put((2, e))

    async def next(self, timeout: float):
        kind, v = await asyncio.wait_for(self.q.get(), timeout)
        if kind == 1:
            raise StopAsyncIteration
        if kind == 2:
            raise v
        return v

    async def close(self) -> None:
        self.task.cancel()
        with contextlib.suppress(BaseException):
            await self.task
        with contextlib.suppress(BaseException):
            await self.agen.aclose()


async def _keepalive(agen, ka: bytes, interval: float | None = None) -> AsyncIterator:
    """Phát lại `agen`; im lặng quá `interval` giây thì chèn `ka`."""
    pump = _Pump(agen)
    try:
        while True:
            try:
                x = await pump.next(interval or KEEPALIVE_S)
            except asyncio.TimeoutError:
                yield ka
                continue
            except StopAsyncIteration:
                return
            yield x
    finally:
        await pump.close()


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
    run_async: bool = Field(False, alias="async")   # true → 202 + id, kết quả lấy ở /v1/history/{id}


def _sse(event: str, data: dict) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


def _speech_headers(engine: str | None, sr: int | None, extra: dict | None = None) -> dict:
    h = {"Cache-Control": "no-store",
         "Access-Control-Expose-Headers": "X-Engine, X-Sample-Rate, X-Audio-Seconds, X-TTFA-Ms, X-RTF, X-Cached, X-History-Id"}
    if engine:
        h["X-Engine"] = engine
    if sr:
        h["X-Sample-Rate"] = str(sr)
    h.update({k: str(v) for k, v in (extra or {}).items() if v is not None})
    return h


def _progress_to_history(hid: str | None):
    """on_progress → meta.progress của bản ghi (UI chế độ async hiện "câu k/n")."""
    if not hid:
        return None
    prog: dict = {}

    def cb(ev: dict) -> None:
        if ev["type"] == "plan":
            prog.update(total=ev["total"], done=0, current=0)
        elif ev["type"] == "segment":
            prog.update(total=ev["total"], current=ev["index"], done=ev["index"] + (ev["state"] == "done"))
        else:
            return
        history.store().update(hid, meta={"progress": dict(prog)})
    return cb


async def _tts_full_recorded(hid: str | None, text: str, kw: dict) -> tuple[bytes, dict]:
    async def work():
        wav, meta = await services.tts_full(text, on_progress=_progress_to_history(hid), **kw)
        if hid:
            st = history.store()
            st.update(hid, status="done", engine=meta["engine"], audio_s=meta["audio_s"], ms=meta["ms"], meta=meta,
                      output_file=st.put_file(hid, "output.wav", wav))
        return wav, meta
    return await _recorded(hid, work)


async def _anext_or_none(gen):
    try:
        return await anext(gen)
    except StopAsyncIteration:
        return None


async def _merge_progress(chunks: AsyncIterator, prog_q: asyncio.Queue) -> AsyncIterator[tuple[str, object]]:
    """Trộn chunk audio với sự kiện tiến độ: ("seg", ev) phát ngay khi có, không đợi chunk kế tiếp."""
    def drain():
        while not prog_q.empty():
            yield "seg", prog_q.get_nowait()

    nxt = asyncio.ensure_future(anext(chunks))
    try:
        while True:
            for item in list(drain()):
                yield item
            pg = asyncio.ensure_future(prog_q.get())
            done, _ = await asyncio.wait({nxt, pg}, return_when=asyncio.FIRST_COMPLETED)
            if pg in done:
                yield "seg", pg.result()
            else:
                pg.cancel()
            if nxt in done:
                try:
                    ch = nxt.result()
                except StopAsyncIteration:
                    for item in list(drain()):
                        yield item
                    return
                yield "chunk", ch
                nxt = asyncio.ensure_future(anext(chunks))
    finally:
        if not nxt.done():
            nxt.cancel()
            with contextlib.suppress(BaseException):
                await nxt


@router.post("/v1/audio/speech")
async def speech(req: SpeechRequest, request: Request):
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
    if req.run_async and sf:
        raise GatewayError("async=true không dùng chung với stream_format", 400, "invalid_request")
    if req.run_async and not history.enabled():
        raise GatewayError("async=true cần bật lịch sử (VV_HISTORY=1)", 400, "history_disabled")
    kw = dict(model=req.model, voice=req.voice, speed=req.speed, normalize=req.normalize)
    mode = "async" if req.run_async else (sf or "sync")
    hid = _new_record("tts", request, {"model": req.model, "voice": req.voice, "chars": len(text), "mode": mode},
                      status="queued" if req.run_async else "running", mode=mode, model=req.model, voice=req.voice,
                      input_text=text, params={"speed": req.speed, "normalize": req.normalize, "stream_format": sf})
    if hid:
        history.store().update(hid, input_file=history.store().put_file(hid, "input.txt", text))

    if req.run_async:
        spawn(hid, lambda: _tts_full_recorded(hid, text, kw))
        return JSONResponse(accepted(hid, "speech"), status_code=202)

    if sf is None:
        wav, meta = await _tts_full_recorded(hid, text, kw)
        headers = _speech_headers(meta["engine"], meta["sample_rate"], {
            "X-Audio-Seconds": meta["audio_s"], "X-TTFA-Ms": meta["ttfa_ms"], "X-RTF": meta["rtf"],
            "X-Cached": int(meta["cached"]), "X-History-Id": hid})
        if fmt == "pcm":
            return Response(wav[44:], media_type="audio/pcm", headers=headers)
        return Response(wav, media_type="audio/wav", headers=headers)

    st = history.store() if hid else None
    if st:
        st.update(hid, status="running")
    t_start = time.perf_counter()
    prog_q: asyncio.Queue = asyncio.Queue()          # sự kiện hàng đợi đoạn (plan/segment) cho SSE
    gen = services.tts_stream(text, **kw, on_progress=prog_q.put_nowait if sf == "sse" else None)
    first_task = asyncio.create_task(_anext_or_none(gen))
    pcms: list[bytes] = []
    out = {"sr": 0, "engine": None}

    def finish(status: str, error: str | None = None) -> None:
        if not st:
            return
        f: dict = {"status": status, "error": error, "ms": round((time.perf_counter() - t_start) * 1000),
                   "engine": out["engine"]}
        if pcms and out["sr"]:
            wav = audio.encode_wav(b"".join(pcms), out["sr"])
            f.update(output_file=st.put_file(hid, "output.wav", wav), audio_s=round(audio.duration_s(wav[44:], out["sr"]), 3),
                     meta={"sample_rate": out["sr"], "partial": status != "done"})
        st.update(hid, **f)

    async def close_gen() -> None:
        if not first_task.done():
            first_task.cancel()
        with contextlib.suppress(BaseException):
            await first_task
        await gen.aclose()

    # Chờ chunk đầu (có hạn với SSE) để lỗi (engine tắt, giọng sai…) trả đúng mã HTTP
    try:
        done, _ = await asyncio.wait({first_task}, timeout=None if sf == "audio" else KEEPALIVE_S)
        first = first_task.result() if done else _PENDING
    except BaseException as e:
        await close_gen()
        finish("cancelled" if isinstance(e, asyncio.CancelledError) else "error", getattr(e, "message", str(e))[:500])
        raise
    if first is None:
        await close_gen()
        finish("error", "không tạo được audio")
        raise GatewayError("không tạo được audio", 502, "engine_error", "server_error")
    if first is not _PENDING:
        out.update(sr=first.sample_rate, engine=first.engine)
    headers = _speech_headers(out["engine"], out["sr"], {"X-History-Id": hid})

    def pcm_of(ch) -> bytes:
        sr = out["sr"]
        pcm = ch.pcm if ch.sample_rate == sr else audio.to_pcm16(audio.resample(audio.from_pcm16(ch.pcm), ch.sample_rate, sr))
        pcms.append(pcm)
        out["engine"] = ch.engine
        return pcm

    async def chunks() -> AsyncIterator:
        nonlocal first
        if first is _PENDING:
            first = await first_task
            if first is None:
                raise GatewayError("không tạo được audio", 502, "engine_error", "server_error")
            out.update(sr=first.sample_rate, engine=first.engine)
        yield first
        async for ch in gen:
            yield ch

    if sf == "audio":
        async def body_audio():
            status, err = "cancelled", None
            try:
                if fmt == "wav":
                    yield audio.wav_stream_header(out["sr"])
                async for ch in chunks():
                    yield pcm_of(ch)
                status = "done"
            except GatewayError as e:
                status, err = "error", e.message
                raise
            finally:
                await close_gen()
                finish(status, err)
        return StreamingResponse(body_audio(), media_type="audio/wav" if fmt == "wav" else "audio/pcm", headers=headers)

    def seg_sse(ev: dict) -> bytes:
        if ev["type"] == "plan":
            return _sse("speech.segments", {"type": "speech.segments", "total": ev["total"], "segments": ev["segments"]})
        return _sse("speech.segment", {**{k: v for k, v in ev.items() if k != "type"}, "type": "speech.segment"})

    async def body_sse():
        t0, n, total = time.perf_counter(), 0, 0.0
        status, err = "cancelled", None
        try:
            async for kind, x in _merge_progress(chunks(), prog_q):
                if kind == "seg":
                    yield seg_sse(x)
                    continue
                ch, pcm = x, pcm_of(x)
                total += audio.duration_s(pcm, out["sr"])
                yield _sse("speech.audio.delta", {
                    "type": "speech.audio.delta", "audio": base64.b64encode(pcm).decode(),
                    "sample_rate": out["sr"], "engine": ch.engine, "text": ch.text, "cached": ch.cached, "index": n,
                    "segment": ch.index})
                n += 1
            yield _sse("speech.audio.done", {"type": "speech.audio.done", "history_id": hid, "usage": {
                "input_tokens": len(text), "output_tokens": int(total * 50), "total_tokens": len(text) + int(total * 50),
                "audio_seconds": round(total, 3), "chunks": n, "engine": out["engine"], "sample_rate": out["sr"],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000)}})
            status = "done"
        except GatewayError as e:
            status, err = "error", e.message
            yield _sse("error", e.body())
        finally:
            await close_gen()
            finish(status, err)

    return StreamingResponse(_keepalive(body_sse(), b": ka\n\n"), media_type="text/event-stream",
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


_AUDIO_EXT = {".wav", ".mp3", ".m4a", ".ogg", ".oga", ".opus", ".webm", ".flac", ".aac", ".mp4", ".wma", ".amr"}


def _stt_body(fmt: str, res, text: str, dur: float, language: str | None, hid: str | None) -> dict:
    body: dict = {"text": text}
    if fmt == "verbose_json":
        body.update(task="transcribe", language=language or "vi", duration=round(dur, 3), engine=res.engine,
                    ms=round(res.ms), rtf=round(res.ms / 1000 / dur, 3) if dur else None,
                    segments=[{"id": 0, "start": 0.0, "end": round(dur, 3), "text": text}])
        if hid:
            body["history_id"] = hid
    return body


@router.post("/v1/audio/transcriptions")
async def transcriptions(request: Request, file: UploadFile = File(...), model: str | None = Form(None),
                         language: str | None = Form(None), response_format: str = Form("json"),
                         stream: str | None = Form(None), postprocess: str | None = Form(None),
                         prompt: str | None = Form(None), temperature: float | None = Form(None),
                         run_async: str | None = Form(None, alias="async")):
    fmt = response_format.lower()
    if fmt not in ("json", "text", "verbose_json"):
        raise GatewayError("response_format chỉ hỗ trợ json | text | verbose_json", 400, "unsupported_format")
    data = await file.read()
    if not data:
        raise GatewayError("file rỗng", 400, "empty_file")
    want_stream, want_async = _truthy(stream), _truthy(run_async)
    if want_async and want_stream:
        raise GatewayError("async=true không dùng chung với stream=true", 400, "invalid_request")
    if want_async and not history.enabled():
        raise GatewayError("async=true cần bật lịch sử (VV_HISTORY=1)", 400, "history_disabled")
    x, sr = await _decode_any(data)
    x16 = audio.resample(x, sr, 16000)
    dur = len(x16) / 16000
    mode = "async" if want_async else ("sse" if want_stream else "sync")
    fname = file.filename or "audio.wav"
    hid = _new_record("stt", request, {"model": model, "file": fname, "bytes": len(data), "audio_s": round(dur, 2), "mode": mode},
                      status="queued" if want_async else "running", mode=mode, model=model, audio_s=round(dur, 3),
                      input_text=fname, params={"postprocess": postprocess, "language": language, "response_format": fmt})
    if hid:
        ext = os.path.splitext(fname)[1].lower()
        st = history.store()
        st.update(hid, input_file=st.put_file(hid, "input" + (ext if ext in _AUDIO_EXT else ".bin"), data))

    def save_text(text: str, **f) -> None:
        if hid:
            st = history.store()
            st.update(hid, status="done", output_text=text, output_file=st.put_file(hid, "output.txt", text), **f)

    if not want_stream:
        async def work():
            res = await services.stt(x16, 16000, model)
            text = await _llm_punctuate(res.text) if postprocess == "llm" else res.text
            save_text(text, engine=res.engine, ms=round(res.ms),
                      meta={"rtf": round(res.ms / 1000 / dur, 3) if dur else None})
            return res, text

        if want_async:
            spawn(hid, lambda: _recorded(hid, work))
            return JSONResponse(accepted(hid, "transcription"), status_code=202)

        task = asyncio.create_task(_recorded(hid, work))
        try:
            done, _ = await asyncio.wait({task}, timeout=KEEPALIVE_S)
        except BaseException:
            task.cancel()
            raise
        hdr = {"X-History-Id": hid} if hid else {}
        if done or fmt == "text":
            res, text = await task
            if fmt == "text":
                return PlainTextResponse(text, headers={"X-Engine": res.engine, **hdr})
            return JSONResponse(_stt_body(fmt, res, text, dur, language, hid), headers={"X-Engine": res.engine, **hdr})

        async def body_json():           # chạy lâu: khoảng trắng đầu body giữ kết nối qua Cloudflare
            try:
                yield b" "
                while not task.done():
                    await asyncio.wait({task}, timeout=KEEPALIVE_S)
                    if not task.done():
                        yield b" "
                try:
                    res, text = task.result()
                except GatewayError as e:
                    yield json.dumps(e.body(), ensure_ascii=False).encode()
                    return
                except Exception as e:   # noqa: BLE001
                    yield json.dumps({"error": {"message": f"{type(e).__name__}: {e}", "type": "server_error",
                                                "code": "internal_error"}}, ensure_ascii=False).encode()
                    return
                yield json.dumps(_stt_body(fmt, res, text, dur, language, hid), ensure_ascii=False).encode()
            finally:
                if not task.done():
                    task.cancel()

        return StreamingResponse(body_json(), media_type="application/json", headers=hdr)

    try:
        engine = await asyncio.to_thread(load_registry().resolve, model, "stt")   # lỗi model trả đúng mã HTTP trước khi stream
    except GatewayError as e:
        if hid:
            history.store().update(hid, status="error", error=e.message)
        raise

    async def body_sse():
        full, status, err, t0, used = "", "cancelled", None, time.perf_counter(), engine.id
        segs: list = []
        try:
            segs = [x16] if dur <= LONG_AUDIO_S else _segments(x16)
            for seg in segs:
                res = await services.stt(seg, 16000, engine.id)
                used = res.engine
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
            yield _sse("transcript.text.done", {"type": "transcript.text.done", "text": full, "history_id": hid,
                                                "usage": {"audio_seconds": round(dur, 3), "segments": len(segs)}})
            status = "done"
        except GatewayError as e:
            status, err = "error", e.message
            yield _sse("error", e.body())
        finally:
            if hid:
                ms = round((time.perf_counter() - t0) * 1000)
                if status == "done":
                    save_text(full, engine=used, ms=ms, meta={"segments": len(segs)})
                else:
                    st = history.store()
                    st.update(hid, status=status, error=err, engine=used, ms=ms, output_text=full or None,
                              output_file=st.put_file(hid, "output.txt", full) if full else None)

    return StreamingResponse(_keepalive(body_sse(), b": ka\n\n"), media_type="text/event-stream",
                             headers={"X-Accel-Buffering": "no", **({"X-History-Id": hid} if hid else {})})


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
                out.append({"id": str(vid), "label": " — ".join(str(p) for p in (v.get("name") or vid, v.get("description")) if p),
                            "gender": v.get("gender")})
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


# Giọng worker không ghi giới tính trong nhãn (NghiTTS/wyoming): tra theo tiền tố tên
_GENDER_BY_NAME = {"ngọc huyền": "female", "thanh phương": "female", "duy onyx": "male"}
_GENDER_WORDS = {"nữ": "female", "female": "female", "nam": "male", "male": "male"}


def voice_gender(vid: str, label: str, given: str | None = None) -> str | None:
    """'female' | 'male' | None. Ưu tiên trường gender của worker, rồi nhãn 'Tên — Nữ · Bắc · …', rồi bảng tên."""
    if given and given.lower() in _GENDER_WORDS:
        return _GENDER_WORDS[given.lower()]
    parts = label.split(" — ", 1)
    if len(parts) == 2:
        g = _GENDER_WORDS.get(parts[1].split("·", 1)[0].strip().lower())
        if g:
            return g
    name = vid.lower()
    return next((g for k, g in _GENDER_BY_NAME.items() if name.startswith(k)), None)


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
    data = [{"id": v["id"], "name": v["label"], "label": v["label"], "engine": engine.id, "source": "worker",
             "gender": voice_gender(v["id"], v["label"], v.get("gender"))} for v in voices]
    for v in lib:
        if v["id"] in ids:                # worker đã liệt kê: bổ sung thông tin đồng ý
            for d in data:
                if d["id"] == v["id"]:
                    d.update(source="library", cloned=True, consent=v.get("consent"), created=v.get("created"))
        else:
            data.append({"id": v["id"], "name": v.get("name", v["id"]), "label": v.get("name", v["id"]), "engine": engine.id,
                         "gender": voice_gender(v["id"], v.get("name", v["id"]), v.get("gender")), "source": "library", "cloned": True, "consent": v.get("consent"), "created": v.get("created")})
    return {"object": "list", "engine": engine.id, "online": online, "default": default,
            "voices": [{"id": d["id"], "label": d["label"], "gender": d.get("gender")} for d in data], "data": data, "clone": engine.clone}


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
