"""One realtime WebSocket session: live transcription and a voice agent, switchable at any time."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import time
import uuid
from dataclasses import dataclass, field

import numpy as np

from ..vad import Vad
from .sentences import SentenceBuffer

log = logging.getLogger("vv.realtime")

SR = 16000
MODES = ("transcription", "agent")
DEFAULT_INSTRUCTIONS = ("Bạn là trợ lý giọng nói tiếng Việt. Trả lời ngắn gọn, tự nhiên, 1–3 câu, "
                        "không dùng markdown, emoji hay danh sách.")
PARTIAL_EVERY_MS = 1000          # audio time between two partial recognitions
PARTIAL_MIN_MS = 600             # do not recognise less speech than this
PARTIAL_WINDOW_S = 20            # re-recognise at most the last 20 s of a long utterance
PARTIAL_SKIP_SILENCE_MS = 300    # no new partial while the speaker has been silent this long
PARTIAL_TIMEOUT_S = 5.0          # a partial that takes longer is dropped (engine busy)
MAX_HISTORY = 20


def _svc():
    from app import services     # looked up lazily so tests can inject a fake module
    return services


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


@dataclass
class Utterance:
    id: str
    mode: str
    start_ms: int
    last_partial_ms: int
    partial_text: str = ""
    partial_task: asyncio.Task | None = None
    done: bool = False


@dataclass
class Response:
    id: str
    t_stop: float                 # perf_counter: speech_stopped (or response.create)
    stt_ms: float = 0.0
    task: asyncio.Task | None = None
    cancel_reason: str | None = None
    text: str = ""
    llm_ms: float = 0.0
    llm_first_ms: float | None = None
    tts_ms: float = 0.0
    ttfb_ms: float | None = None
    chunks: int = 0
    errors: list[str] = field(default_factory=list)


class _Resampler:
    """Streaming resampler to 16 kHz (identity when already 16 kHz)."""

    def __init__(self, sr_in: int):
        self.sr_in = sr_in
        self._rs = None
        if sr_in != SR:
            import soxr
            self._rs = soxr.ResampleStream(sr_in, SR, 1, dtype="float32")

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self._rs is None:
            return x
        return self._rs.resample_chunk(x)


class Session:
    def __init__(self, ws, **initial):
        self.ws = ws
        self.cfg: dict = {
            "mode": "transcription", "stt_model": None, "tts_model": None, "voice": None,
            "instructions": None, "llm_model": None, "input_sample_rate": SR, "partials": True,
            "vad": {"threshold": 0.5, "silence_ms": 600, "prefix_ms": 300},
        }
        self._out: asyncio.Queue = asyncio.Queue()
        self._sender: asyncio.Task | None = None
        self._tasks: set[asyncio.Task] = set()
        self._final_lock = asyncio.Lock()       # keeps `completed` events in utterance order
        self._utt: Utterance | None = None
        self._resp: Response | None = None
        self._history: list[dict] = []
        self._vad_pending: dict | None = None
        self.vad: Vad = Vad(**self.cfg["vad"])
        self._resample = _Resampler(SR)
        self._tts_sr: int | None = None
        self.closed = False
        if initial:
            self._apply(initial, emit=False)

    # ------------------------------------------------------------------ plumbing
    def emit(self, type_: str, **kw):
        if not self.closed:
            self._out.put_nowait({"type": type_, **kw})

    def error(self, message: str, code: str = "error", **extra):
        log.warning("realtime error %s: %s", code, message)
        self.emit("error", error={"message": message, "code": code, "type": "realtime_error", **extra})

    def _spawn(self, coro) -> asyncio.Task:
        t = asyncio.create_task(coro)
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)
        return t

    async def _send_loop(self):
        while True:
            ev = await self._out.get()
            if ev is None:
                return
            try:
                await self.ws.send_text(json.dumps(ev, ensure_ascii=False))
            except Exception:
                self.closed = True
                return

    def session_view(self) -> dict:
        v = {k: self.cfg[k] for k in ("mode", "stt_model", "tts_model", "voice", "instructions", "llm_model",
                                      "input_sample_rate", "partials", "vad")}
        v.update(id=getattr(self, "id", None), input_audio_format="pcm16", output_audio_format="pcm16",
                 tts_sample_rate=self._tts_sr, vad_backend=self.vad.backend)
        return v

    async def _resolve_tts_sr(self):
        try:
            from app.config import load_registry
            reg = load_registry()
            eng = await asyncio.to_thread(reg.resolve, self.cfg["tts_model"], "tts", True)
            self._tts_sr = eng.sample_rate
        except Exception as e:      # registry down / unknown model: the real rate arrives with the audio
            log.debug("tts sample rate not resolved: %s", e)
            self._tts_sr = None

    # ------------------------------------------------------------------ lifecycle
    async def run(self):
        self.id = _new_id("sess")
        self._sender = asyncio.create_task(self._send_loop())
        await self._resolve_tts_sr()
        self.emit("session.created", session=self.session_view())
        try:
            while True:
                msg = await self.ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    self._on_pcm(msg["bytes"])
                elif msg.get("text") is not None:
                    await self._on_text(msg["text"])
        except Exception as e:
            if not self.closed:
                log.exception("realtime session crashed: %s", e)
        finally:
            await self.close()

    async def close(self):
        self.closed = True
        for t in list(self._tasks):
            t.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        if self._sender:
            self._out.put_nowait(None)
            self._sender.cancel()
            await asyncio.gather(self._sender, return_exceptions=True)

    # ------------------------------------------------------------------ client events
    async def _on_text(self, raw: str):
        try:
            ev = json.loads(raw)
            typ = ev["type"]
        except Exception:
            return self.error("Sự kiện phải là JSON có trường 'type'", "invalid_event")
        try:
            if typ == "input_audio_buffer.append":
                self._on_pcm(base64.b64decode(ev.get("audio", ""), validate=False))
            elif typ == "session.update":
                self._apply(ev.get("session") or {})
                await self._resolve_tts_sr()
                self.emit("session.updated", session=self.session_view())
            elif typ == "input_audio_buffer.commit":
                self._commit()
            elif typ == "input_audio_buffer.clear":
                self._clear()
            elif typ == "response.cancel":
                if not self._cancel_response("client"):
                    self.error("Không có câu trả lời nào đang chạy", "no_active_response")
            elif typ == "response.create":
                self._create_response_from_text(ev.get("text") or (ev.get("response") or {}).get("text"))
            else:
                self.error(f"Sự kiện '{typ}' chưa được hỗ trợ", "unknown_event")
        except Exception as e:
            log.exception("handling %s", typ)
            self.error(f"{type(e).__name__}: {e}", "internal_error")

    def _apply(self, upd: dict, emit: bool = True):
        if "mode" in upd and upd["mode"] is not None:
            if upd["mode"] not in MODES:
                self.error(f"mode phải là một trong {MODES}", "invalid_mode")
            else:
                if upd["mode"] != self.cfg["mode"]:
                    log.info("mode %s -> %s", self.cfg["mode"], upd["mode"])
                    if upd["mode"] == "transcription":
                        self._cancel_response("mode_change")
                self.cfg["mode"] = upd["mode"]
        for k in ("stt_model", "tts_model", "voice", "instructions", "llm_model"):
            if k in upd:
                self.cfg[k] = upd[k] or None
        if "partials" in upd:
            self.cfg["partials"] = bool(upd["partials"])
        if "vad" in upd and isinstance(upd["vad"], dict):
            self.cfg["vad"] = {**self.cfg["vad"], **{k: v for k, v in upd["vad"].items()
                                                     if k in ("threshold", "silence_ms", "prefix_ms")}}
            self._vad_pending = dict(self.cfg["vad"])
            self._apply_vad()
        sr = upd.get("input_sample_rate")
        if sr:
            try:
                sr = int(sr)
                if not 8000 <= sr <= 96000:
                    raise ValueError
            except ValueError:
                self.error("input_sample_rate phải trong 8000..96000", "invalid_sample_rate")
            else:
                if sr != self.cfg["input_sample_rate"]:
                    self.cfg["input_sample_rate"] = sr
                    self._resample = _Resampler(sr)

    def _apply_vad(self):
        if self._vad_pending is not None and not self.vad.in_speech:
            self.vad = Vad(**self._vad_pending)
            self._vad_pending = None

    # ------------------------------------------------------------------ audio in
    def _on_pcm(self, pcm16: bytes):
        if len(pcm16) < 2:
            return
        if len(pcm16) % 2:
            pcm16 = pcm16[:-1]
        x = np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0
        x = self._resample(x)
        for kind, t_ms, seg in self.vad.feed(x):
            if kind == "start":
                self._on_start(t_ms)
            else:
                self._on_end(t_ms, seg)
        self._maybe_partial()

    def _on_start(self, t_ms: int):
        utt = Utterance(id=_new_id("item"), mode=self.cfg["mode"], start_ms=t_ms, last_partial_ms=self.vad.now_ms())
        self._utt = utt
        self.emit("input_audio_buffer.speech_started", item_id=utt.id, audio_start_ms=t_ms)
        if utt.mode == "agent":
            self._cancel_response("barge_in")

    def _on_end(self, t_ms: int, seg: np.ndarray | None):
        utt, self._utt = self._utt, None
        self._apply_vad()
        if utt is None:
            return
        utt.done = True
        if utt.partial_task:
            utt.partial_task.cancel()
        t_stop = time.perf_counter()
        self.emit("input_audio_buffer.speech_stopped", item_id=utt.id, audio_end_ms=t_ms,
                  discarded=seg is None)
        if seg is not None:
            self._spawn(self._finalize(utt, seg, t_stop))

    def _commit(self):
        ev = self.vad.force_end()
        if ev is None:
            return self.error("Không có đoạn âm thanh nào đang thu để chốt", "input_audio_buffer_commit_empty")
        self._on_end(ev[1], ev[2])

    def _clear(self):
        if self._utt and self._utt.partial_task:
            self._utt.partial_task.cancel()
        self._utt = None
        self.vad.reset()
        self.emit("input_audio_buffer.cleared")

    # ------------------------------------------------------------------ STT
    def _maybe_partial(self):
        utt = self._utt
        if not (utt and self.cfg["partials"] and self.vad.in_speech):
            return
        if utt.partial_task and not utt.partial_task.done():
            return                                   # engine still busy with the previous one: skip, never queue up
        if self.vad.trailing_silence_ms >= PARTIAL_SKIP_SILENCE_MS:
            return                                   # the utterance is probably ending: the final will cover it
        now = self.vad.now_ms()
        if now - utt.last_partial_ms < PARTIAL_EVERY_MS:
            return
        seg = self.vad.current_segment()
        if seg is None or len(seg) < PARTIAL_MIN_MS * SR // 1000:
            return
        utt.last_partial_ms = now
        utt.partial_task = self._spawn(self._partial(utt, seg[-PARTIAL_WINDOW_S * SR:]))

    async def _partial(self, utt: Utterance, audio: np.ndarray):
        svc = _svc()
        try:
            res = await asyncio.wait_for(
                svc.stt(audio, SR, self.cfg["stt_model"], priority=svc.PRIORITY_REALTIME), PARTIAL_TIMEOUT_S)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            return
        except Exception as e:
            return self.error(f"STT (partial): {e}", "stt_error")
        text = (res.text or "").strip()
        if utt.done or not text or text == utt.partial_text:
            return
        prev, utt.partial_text = utt.partial_text, text
        replace = not text.startswith(prev)
        self.emit("conversation.item.input_audio_transcription.delta", item_id=utt.id,
                  delta=text if replace else text[len(prev):], text=text, replace=replace, partial=True)

    async def _finalize(self, utt: Utterance, seg: np.ndarray, t_stop: float):
        svc = _svc()
        async with self._final_lock:
            try:
                res = await svc.stt(seg, SR, self.cfg["stt_model"], priority=svc.PRIORITY_REALTIME)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self.error(f"STT: {e}", "stt_error", item_id=utt.id)
                return
        text = (res.text or "").strip()
        wait_ms = (time.perf_counter() - t_stop) * 1000
        self.emit("conversation.item.input_audio_transcription.completed", item_id=utt.id, transcript=text,
                  stt_ms=round(res.ms, 1), wait_ms=round(wait_ms, 1), audio_s=round(len(seg) / SR, 2),
                  engine=getattr(res, "engine", None), mode=utt.mode)
        if utt.mode == "agent" and text and self.cfg["mode"] == "agent":
            self._start_response(text, t_stop, res.ms)

    # ------------------------------------------------------------------ agent
    def _create_response_from_text(self, text: str | None):
        if text:
            self._start_response(text.strip(), time.perf_counter(), 0.0)
        elif self._history and self._history[-1]["role"] == "user":
            self._start_response(None, time.perf_counter(), 0.0)
        else:
            self.error("response.create cần trường 'text' hoặc một lượt người dùng đang chờ", "invalid_request")

    def _start_response(self, user_text: str | None, t_stop: float, stt_ms: float):
        self._cancel_response("superseded")
        if user_text:
            self._history.append({"role": "user", "content": user_text})
        resp = Response(id=_new_id("resp"), t_stop=t_stop, stt_ms=stt_ms)
        self._resp = resp
        resp.task = self._spawn(self._respond(resp))

    def _cancel_response(self, reason: str) -> bool:
        resp = self._resp
        if resp is None or resp.task is None or resp.task.done():
            return False
        resp.cancel_reason = reason
        resp.task.cancel()
        return True

    def _usage(self, r: Response) -> dict:
        return {"llm_ms": round(r.llm_ms, 1), "llm_first_ms": None if r.llm_first_ms is None else round(r.llm_first_ms, 1),
                "ttfb_ms": None if r.ttfb_ms is None else round(r.ttfb_ms, 1), "tts_ms": round(r.tts_ms, 1),
                "stt_ms": round(r.stt_ms, 1), "audio_chunks": r.chunks,
                "endpoint_ms": self.cfg["vad"]["silence_ms"]}

    async def _respond(self, r: Response):
        llm_task: asyncio.Task | None = None
        status = "completed"
        try:
            self.emit("response.created", response={"id": r.id, "status": "in_progress"})
            q: asyncio.Queue = asyncio.Queue()
            llm_task = asyncio.create_task(self._llm_pump(r, q))
            while True:
                sentence = await q.get()
                if sentence is None:
                    break
                await self._speak(r, sentence)
            await llm_task
            if r.errors:
                status = "failed"
            if r.text:
                self._history.append({"role": "assistant", "content": r.text})
                del self._history[:-MAX_HISTORY]
            self.emit("response.audio_transcript.done", response_id=r.id, transcript=r.text)
        except asyncio.CancelledError:
            status = "cancelled"
            if r.text:
                self._history.append({"role": "assistant", "content": r.text})
                del self._history[:-MAX_HISTORY]
            if not self.closed:
                self.emit("response.cancelled", response_id=r.id, reason=r.cancel_reason or "cancelled")
        except Exception as e:
            status = "failed"
            self.error(f"{type(e).__name__}: {e}", "response_error", response_id=r.id)
        finally:
            if llm_task is not None and not llm_task.done():
                llm_task.cancel()
            if llm_task is not None:
                await asyncio.gather(llm_task, return_exceptions=True)
            if not self.closed:
                self.emit("response.done", response={"id": r.id, "status": status,
                                                     "status_details": {"reason": r.cancel_reason} if r.cancel_reason else None,
                                                     "transcript": r.text}, usage=self._usage(r))

    async def _llm_pump(self, r: Response, q: asyncio.Queue):
        svc = _svc()
        instr = self.cfg["instructions"] or _default_system()
        messages = [{"role": "system", "content": instr}] + self._history[-MAX_HISTORY:]
        sb = SentenceBuffer()
        t0 = time.perf_counter()
        gen = svc.llm_stream(messages, self.cfg["llm_model"])
        try:
            async for delta in gen:
                if not delta:
                    continue
                if r.llm_first_ms is None:
                    r.llm_first_ms = (time.perf_counter() - t0) * 1000
                r.text += delta
                self.emit("response.text.delta", response_id=r.id, delta=delta)
                for s in sb.push(delta):
                    q.put_nowait(s)
            for s in sb.flush():
                q.put_nowait(s)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            r.errors.append(str(e))
            self.error(f"LLM: {e}", "llm_error", response_id=r.id)
            for s in sb.flush():
                q.put_nowait(s)
        finally:
            r.llm_ms = (time.perf_counter() - t0) * 1000
            with contextlib.suppress(Exception):
                await gen.aclose()
            q.put_nowait(None)

    async def _speak(self, r: Response, sentence: str):
        svc = _svc()
        t0 = time.perf_counter()
        gen = svc.tts_stream(sentence, model=self.cfg["tts_model"], voice=self.cfg["voice"],
                             priority=svc.PRIORITY_REALTIME)
        try:
            async for ch in gen:
                if r.ttfb_ms is None:
                    r.ttfb_ms = (time.perf_counter() - r.t_stop) * 1000
                r.chunks += 1
                self._tts_sr = ch.sample_rate
                self.emit("response.audio.delta", response_id=r.id, audio=base64.b64encode(ch.pcm).decode(),
                          sample_rate=ch.sample_rate, engine=ch.engine, text=ch.text)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            r.errors.append(str(e))
            self.error(f"TTS: {e}", "tts_error", response_id=r.id)
        finally:
            r.tts_ms += (time.perf_counter() - t0) * 1000
            with contextlib.suppress(Exception):
                await gen.aclose()


def _default_system() -> str:
    try:
        from app.config import load_registry
        return (load_registry().llm or {}).get("system") or DEFAULT_INSTRUCTIONS
    except Exception:
        return DEFAULT_INSTRUCTIONS
