"""API dùng chung của gateway (HTTP API và realtime đều gọi vào đây).

tts_stream / tts_full / stt / llm_stream / job — chữ ký cố định theo docs/gateway-internals.md.
Hàng đợi ưu tiên: mỗi worker (theo url) một slot chạy (CPU = 1 job), realtime chen trước HTTP, HTTP trước batch.
"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import heapq
import json
import logging
import os
import struct
import time
from dataclasses import dataclass
from typing import AsyncContextManager, AsyncIterator, Callable

import httpx
import numpy as np

from . import audio
from .chunking import split_sentences
from .config import MAX_CHARS, TTS_CACHE_DIR, load_registry
from .errors import GatewayError
from .events import bus
from .registry import Engine
from .textnorm.vi import normalize_vi

log = logging.getLogger("vv.services")

PRIORITY_REALTIME, PRIORITY_HTTP, PRIORITY_BATCH = 0, 1, 2


@dataclass
class AudioChunk:
    pcm: bytes            # s16le mono
    sample_rate: int
    engine: str           # engine id thực chạy
    text: str             # câu tương ứng (đã chuẩn hoá)
    cached: bool = False  # lấy từ cache TTS
    ms: float = 0.0       # thời gian worker tổng hợp câu này (0 nếu từ cache)
    index: int = -1       # thứ tự đoạn (câu) trong input, 0-based; -1 = không rõ


@dataclass
class SttResult:
    text: str
    engine: str
    ms: float             # thời gian nhận dạng
    audio_s: float


# ---------------------------------------------------------------- http client (một client mỗi event loop)
_clients: dict[int, httpx.AsyncClient] = {}


def client() -> httpx.AsyncClient:
    loop = asyncio.get_running_loop()
    c = _clients.get(id(loop))
    if c is None or c.is_closed:
        _clients.clear()
        c = httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=3.0))
        _clients[id(loop)] = c
    return c


# ---------------------------------------------------------------- hàng đợi ưu tiên
class _Gate:
    def __init__(self, capacity: int = 1) -> None:
        self.capacity, self.running, self._heap, self._seq = capacity, 0, [], 0

    async def acquire(self, priority: int) -> None:
        if self.running < self.capacity and not self._heap:
            self.running += 1
            return
        fut = asyncio.get_running_loop().create_future()
        self._seq += 1
        heapq.heappush(self._heap, (priority, self._seq, fut))
        try:
            await fut
        except asyncio.CancelledError:
            if fut.done() and not fut.cancelled():   # đã được cấp slot đúng lúc bị huỷ → trả lại
                self.release()
            else:
                fut.cancel()
            raise

    def release(self) -> None:
        self.running -= 1
        while self._heap and self.running < self.capacity:
            _, _, fut = heapq.heappop(self._heap)
            if fut.cancelled():
                continue
            self.running += 1
            fut.set_result(None)
            break

    @property
    def waiting(self) -> int:
        return sum(1 for _, _, f in self._heap if not f.cancelled())


_gates: dict[str, _Gate] = {}


def gate_for(engine: Engine) -> _Gate:
    return _gates.setdefault(engine.url, _Gate(1))


@contextlib.asynccontextmanager
async def _slot(engine: Engine, priority: int):
    g = gate_for(engine)
    t0 = time.perf_counter()
    await g.acquire(priority)
    try:
        yield (time.perf_counter() - t0) * 1000
    finally:
        g.release()


def queue_depths() -> dict[str, dict]:
    return {url: {"running": g.running, "waiting": g.waiting} for url, g in _gates.items()}


# ---------------------------------------------------------------- job (dashboard)
@contextlib.asynccontextmanager
async def _job(kind: str, engine: str, label: str):
    j: dict = {"id": bus.next_job_id(), "kind": kind, "engine": engine, "provider": engine,
               "label": label[:80], "state": "running", "t0": int(time.time() * 1000)}
    bus.job_event(dict(j))
    t0 = time.perf_counter()
    try:
        yield j
    except BaseException as e:      # kể cả huỷ (client ngắt)
        j.update(state="cancelled" if isinstance(e, (asyncio.CancelledError, GeneratorExit)) else "error",
                 error=str(e)[:300], ms=round((time.perf_counter() - t0) * 1000))
        bus.job_event(dict(j))
        raise
    else:
        j.update(state="done", ms=round((time.perf_counter() - t0) * 1000))
        bus.job_event(dict(j))


def job(kind: str, engine: str, label: str) -> AsyncContextManager[dict]:
    """Ghi nhận một job cho dashboard (/events 'job'); dict trả về để gán audio_s, rtf, text."""
    return _job(kind, engine, label)


# ---------------------------------------------------------------- TTS
def _cache_path(engine_id: str, voice: str | None, speed: float, text: str):
    h = hashlib.sha256(f"{engine_id}\x00{voice or ''}\x00{speed:.3f}\x00{text}".encode()).hexdigest()
    return TTS_CACHE_DIR / f"{h}.wav"


def _cache_get(engine_id: str, voice, speed, text) -> tuple[bytes, int] | None:
    p = _cache_path(engine_id, voice, speed, text)
    try:
        x, sr = audio.decode_wav(p.read_bytes())
    except (OSError, ValueError):
        return None
    return audio.to_pcm16(x), sr


def _cache_put(engine_id: str, voice, speed, text, pcm: bytes, sr: int) -> None:
    try:
        TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        p = _cache_path(engine_id, voice, speed, text)
        tmp = p.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(audio.encode_wav(pcm, sr))
        os.replace(tmp, p)
    except OSError as e:           # cache hỏng không được làm hỏng request
        log.warning("không ghi được cache TTS: %s", e)


def _worker_error(engine: Engine, status: int, body: bytes) -> GatewayError:
    msg = body.decode("utf-8", "replace")[:300]
    try:
        j = json.loads(msg)
        e = j.get("error", j) if isinstance(j, dict) else j
        msg = e.get("message", msg) if isinstance(e, dict) else str(e)
    except Exception:
        pass
    if 400 <= status < 500:
        return GatewayError(f"{engine.id}: {msg}", status, "engine_rejected")
    return GatewayError(f"engine {engine.id} lỗi {status}: {msg}", 502, "engine_error", "server_error")


def _unavailable(engine: Engine, e: Exception) -> GatewayError:
    return GatewayError(f"engine {engine.id} không phản hồi ({type(e).__name__}); bật bằng POST /v1/engines/{engine.id}/start",
                        503, "engine_unavailable", "server_error")


def _payload(text: str, voice: str | None, speed: float, **extra) -> dict:
    p: dict = {"input": text, "response_format": "wav", **extra}
    if voice:
        p["voice"] = voice
    if speed and abs(speed - 1.0) > 1e-6:
        p["speed"] = speed
    return p


async def _iter_native(engine: Engine, text: str, voice, speed) -> AsyncIterator[tuple[bytes, int]]:
    """Worker `stream: native`: stream_format=audio → body chunked (WAV header streaming + PCM, hoặc PCM thô)."""
    url = engine.url.rstrip("/") + "/v1/audio/speech"
    sr, buf, started, carry = engine.sample_rate, b"", False, b""
    min_bytes = int(sr * 2 * 0.1)
    async with client().stream("POST", url, json=_payload(text, voice, speed, stream_format="audio")) as r:
        if r.status_code != 200:
            raise _worker_error(engine, r.status_code, await r.aread())
        async for data in r.aiter_bytes():
            if not started:
                buf += data
                if len(buf) < 44 and buf[:4] == b"RIFF":
                    continue
                if buf[:4] == b"RIFF":
                    i = buf.find(b"data")
                    if i < 0 or len(buf) < i + 8:
                        continue
                    sr = struct.unpack("<I", buf[24:28])[0] or sr
                    data, buf = buf[i + 8:], b""
                else:
                    data, buf = buf, b""
                started = True
                min_bytes = int(sr * 2 * 0.1)
            carry += data
            if len(carry) >= min_bytes:
                n = len(carry) // 2 * 2
                yield carry[:n], sr
                carry = carry[n:]
        if carry[: len(carry) // 2 * 2]:
            yield carry[: len(carry) // 2 * 2], sr


async def _synth_one(engine: Engine, text: str, voice, speed, priority: int) -> AsyncIterator[AudioChunk]:
    """Một câu qua một engine cụ thể: cache → worker."""
    hit = _cache_get(engine.id, voice, speed, text)
    if hit:
        yield AudioChunk(hit[0], hit[1], engine.id, text, cached=True)
        return
    t0 = time.perf_counter()
    try:
        async with _slot(engine, priority):
            if engine.stream == "native":
                pcms, sr = [], engine.sample_rate
                first = True
                async for pcm, sr in _iter_native(engine, text, voice, speed):
                    pcms.append(pcm)
                    yield AudioChunk(pcm, sr, engine.id, text if first else "",
                                     ms=(time.perf_counter() - t0) * 1000)
                    first = False
                if pcms:
                    _cache_put(engine.id, voice, speed, text, b"".join(pcms), sr)
                return
            url = engine.url.rstrip("/") + "/v1/audio/speech"
            r = await client().post(url, json=_payload(text, voice, speed))
            if r.status_code != 200:
                raise _worker_error(engine, r.status_code, r.content)
    except (httpx.TransportError, httpx.TimeoutException) as e:
        raise _unavailable(engine, e) from e
    ms = (time.perf_counter() - t0) * 1000
    try:
        x, sr = audio.decode_wav(r.content)
    except ValueError as e:
        raise GatewayError(f"engine {engine.id} trả audio không đọc được: {e}", 502, "engine_error", "server_error") from e
    pcm = audio.to_pcm16(x)
    _cache_put(engine.id, voice, speed, text, pcm, sr)
    yield AudioChunk(pcm, sr, engine.id, text, ms=ms)


class _TtsState:
    def __init__(self, engine: Engine, voice: str | None) -> None:
        self.engine, self.voice, self.tried = engine, voice, {engine.id}


async def _synth_sentence(st: _TtsState, text: str, speed: float, priority: int) -> AsyncIterator[AudioChunk]:
    """Một câu, có dự phòng: engine lỗi trước khi ra chunk nào → engine realtime nhanh nhất khác."""
    reg = load_registry()
    while True:
        yielded = False
        try:
            async for ch in _synth_one(st.engine, text, st.voice, speed, priority):
                yielded = True
                yield ch
            return
        except GatewayError as e:
            if yielded or e.status < 500:
                raise
            reg.mark_down(st.engine)
            fb = await asyncio.to_thread(reg.fallback, "tts", st.engine)
            if fb is None or fb.id in st.tried:
                raise
            log.warning("TTS %s lỗi (%s) → dự phòng %s", st.engine.id, e.message, fb.id)
            st.engine, st.voice = fb, None          # giọng của engine cũ không dùng được cho engine mới
            st.tried.add(fb.id)


# Số chunk tổng hợp trước (lookahead) chờ người đọc. Lớn để worker không phải dừng khi mạng/client chậm nhịp;
# chunk stream gốc chỉ ~0,1 s nên 64 chunk ≈ vài giây audio.
LOOKAHEAD_CHUNKS = 64

ProgressFn = Callable[[dict], None]


def _emit(cb: ProgressFn | None, ev: dict) -> None:
    if cb is None:
        return
    try:
        cb(ev)
    except Exception:          # noqa: BLE001 - người quan sát lỗi không được làm hỏng TTS
        log.exception("on_progress lỗi")


async def tts_stream(text: str, model: str | None = None, voice: str | None = None, speed: float = 1.0,
                     normalize: bool = True, priority: int = PRIORITY_HTTP,
                     on_progress: ProgressFn | None = None) -> AsyncIterator[AudioChunk]:
    """Chuẩn hoá → tách câu → mỗi câu: cache hoặc gọi worker (native stream nếu có) → yield chunk ngay.
    Hủy (aclose/cancel) dừng request đang chạy tới worker (tác vụ sản xuất bị huỷ).

    Hàng đợi đoạn quan sát được: `on_progress(ev)` nhận
      {"type": "plan", "total", "segments": [câu…]}                    một lần, trước khi tổng hợp
      {"type": "segment", "index", "total", "state": "running"}       bắt đầu đoạn (gồm cả chờ slot worker)
      {"type": "segment", "index", "total", "state": "done", "cached", "ms", "audio_s", "engine"}
    Job trên dashboard (/events) cũng mang `segments: {total, done, current}` khi input có nhiều đoạn."""
    reg = load_registry()
    engine = await asyncio.to_thread(reg.resolve, model, "tts", priority == PRIORITY_REALTIME)
    norm = normalize_vi(text) if normalize else text.strip()
    sentences = split_sentences(norm, MAX_CHARS)
    if not sentences:
        raise GatewayError("'input' không có nội dung đọc được", 400, "empty_input")
    total = len(sentences)
    st = _TtsState(engine, voice or None)
    q: asyncio.Queue = asyncio.Queue(maxsize=LOOKAHEAD_CHUNKS)
    _emit(on_progress, {"type": "plan", "total": total, "segments": sentences})

    async with job("tts", engine.id, text) as j:
        def seg_state(i: int, state: str, **extra) -> None:
            if total > 1:                  # realtime gọi từng câu một: không spam dashboard
                j["segments"] = {"total": total, "done": i + (state == "done"), "current": i}
                bus.job_event(dict(j))
            _emit(on_progress, {"type": "segment", "index": i, "total": total, "state": state, **extra})

        async def produce() -> None:
            try:
                for i, s in enumerate(sentences):
                    seg_state(i, "running")
                    t1, dur, cached, eng = time.perf_counter(), 0.0, True, st.engine.id
                    async for ch in _synth_sentence(st, s, speed, priority):
                        ch.index = i
                        dur += audio.duration_s(ch.pcm, ch.sample_rate)
                        cached, eng = cached and ch.cached, ch.engine
                        await q.put(ch)
                    # "done" đi qua cùng hàng đợi với chunk: người nhận thấy nó sau chunk cuối của đoạn
                    await q.put(("done", i, dict(cached=cached, engine=eng, audio_s=round(dur, 3),
                                                 ms=round((time.perf_counter() - t1) * 1000))))
                await q.put(None)
            except asyncio.CancelledError:
                raise
            except BaseException as e:   # noqa: BLE001 - chuyển cho người tiêu thụ
                await q.put(e)

        t0 = time.perf_counter()
        task = asyncio.create_task(produce())
        audio_s = synth_ms = 0.0
        try:
            while True:
                item = await q.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                if isinstance(item, tuple):
                    seg_state(item[1], item[0], **item[2])
                    continue
                if "ttfa_ms" not in j:
                    j["ttfa_ms"] = round((time.perf_counter() - t0) * 1000)
                audio_s += audio.duration_s(item.pcm, item.sample_rate)
                synth_ms += item.ms
                j["engine"] = item.engine
                yield item
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
            j["audio_s"] = round(audio_s, 2)
            if audio_s and synth_ms:
                j["rtf"] = round(synth_ms / 1000 / audio_s, 3)
            j["text"] = text[:200]


async def tts_full(text: str, **kw) -> tuple[bytes, dict]:
    """Đọc cả đoạn → (wav bytes, meta: engine, sample_rate, ms, audio_s, cached, ttfa_ms)."""
    t0 = time.perf_counter()
    parts: list[np.ndarray] = []
    sr0, eng, cached, n, ttfa, synth_ms = 0, "", True, 0, 0.0, 0.0
    gen = tts_stream(text, **kw)
    try:
        async for ch in gen:
            if not parts:
                ttfa = (time.perf_counter() - t0) * 1000
            x = audio.from_pcm16(ch.pcm)
            sr0 = sr0 or ch.sample_rate
            parts.append(audio.resample(x, ch.sample_rate, sr0))
            eng, cached, n, synth_ms = ch.engine, cached and ch.cached, n + 1, synth_ms + ch.ms
    finally:
        await gen.aclose()
    x = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    ms = (time.perf_counter() - t0) * 1000
    dur = len(x) / sr0 if sr0 else 0.0
    meta = {"engine": eng, "sample_rate": sr0, "ms": round(ms), "audio_s": round(dur, 3), "cached": cached,
            "ttfa_ms": round(ttfa), "chunks": n, "rtf": round(ms / 1000 / dur, 3) if dur else None}
    return audio.encode_wav(x, sr0 or 22050), meta


# ---------------------------------------------------------------- STT
def capitalize_vi(text: str) -> str:
    """Viết hoa đầu câu (worker thường trả chữ thường, không dấu câu)."""
    import re
    t = (text or "").strip()
    if not t:
        return t
    if t.isupper():                      # vài engine (gipformer) trả toàn chữ HOA
        t = t.lower()
    t = t[0].upper() + t[1:]
    return re.sub(r"([.!?]\s+)(\w)", lambda m: m.group(1) + m.group(2).upper(), t)


async def _stt_one(engine: Engine, wav: bytes, priority: int) -> dict:
    url = engine.url.rstrip("/") + "/transcribe"
    try:
        async with _slot(engine, priority):
            r = await client().post(url, params={"engine": engine.engine or engine.id}, content=wav,
                                    headers={"content-type": "audio/wav"})
    except (httpx.TransportError, httpx.TimeoutException) as e:
        raise _unavailable(engine, e) from e
    if r.status_code != 200:
        raise _worker_error(engine, r.status_code, r.content)
    return r.json()


async def stt(audio_in: np.ndarray, sample_rate: int, model: str | None = None,
              priority: int = PRIORITY_HTTP) -> SttResult:
    """peak-normalize, resample 16 kHz, gửi worker, viết hoa đầu câu."""
    reg = load_registry()
    engine = await asyncio.to_thread(reg.resolve, model, "stt", priority == PRIORITY_REALTIME)
    x = audio.resample(np.asarray(audio_in, dtype=np.float32), sample_rate, 16000)
    x = audio.peak_normalize(x, 0.7)
    wav = audio.encode_wav(x, 16000)
    dur = len(x) / 16000
    tried = {engine.id}
    async with job("stt", engine.id, f"audio {dur:.1f} s") as j:
        while True:
            try:
                res = await _stt_one(engine, wav, priority)
                break
            except GatewayError as e:
                if e.status < 500:
                    raise
                reg.mark_down(engine)
                fb = await asyncio.to_thread(reg.fallback, "stt", engine)
                if fb is None or fb.id in tried:
                    raise
                log.warning("STT %s lỗi (%s) → dự phòng %s", engine.id, e.message, fb.id)
                engine = fb
                tried.add(fb.id)
        text = capitalize_vi(res.get("text", ""))
        ms = float(res.get("ms", 0))
        j.update(engine=engine.id, audio_s=round(dur, 2), rtf=round(ms / 1000 / dur, 3) if dur else None,
                 text=text[:200], load_ms=res.get("load_ms"))
        return SttResult(text=text, engine=engine.id, ms=ms, audio_s=dur)


# ---------------------------------------------------------------- LLM
class _ThinkFilter:
    """Lọc <think>…</think> trong luồng delta (thẻ có thể bị cắt giữa hai delta)."""
    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self) -> None:
        self.buf, self.inside, self.started = "", False, False

    def feed(self, s: str) -> str:
        self.buf += s
        out = ""
        while True:
            tag = self.CLOSE if self.inside else self.OPEN
            i = self.buf.find(tag)
            if i >= 0:
                if not self.inside:
                    out += self.buf[:i]
                self.buf = self.buf[i + len(tag):]
                self.inside = not self.inside
                continue
            keep = 0                               # giữ lại đuôi có thể là đầu thẻ
            for k in range(min(len(tag) - 1, len(self.buf)), 0, -1):
                if tag.startswith(self.buf[-k:]):
                    keep = k
                    break
            if not self.inside:
                out += self.buf[: len(self.buf) - keep]
            self.buf = self.buf[len(self.buf) - keep:]
            break
        if not self.started:
            out = out.lstrip()
            self.started = bool(out)
        return out

    def flush(self) -> str:
        out = "" if self.inside else self.buf
        self.buf = ""
        return out.lstrip() if not self.started else out


def _split_system(messages: list[dict]) -> tuple[str | None, list[dict]]:
    """OpenAI-style messages → (system, messages chỉ user/assistant) cho Messages API của Anthropic."""
    sys_parts = [str(m.get("content", "")) for m in messages if m.get("role") == "system"]
    rest = [{"role": m["role"], "content": str(m.get("content", ""))} for m in messages if m.get("role") in ("user", "assistant")]
    while rest and rest[0]["role"] != "user":       # Messages API: lượt đầu phải là user
        rest.pop(0)
    return ("\n\n".join(p for p in sys_parts if p) or None), rest


_anthropic_clients: dict[tuple, object] = {}


def _anthropic_client(api_key: str | None, auth_token: str | None, base_url: str | None):
    """api_key → x-api-key; auth_token (access token OAuth) → Authorization: Bearer. Cả hai None: SDK tự đọc
    ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN / profile `ant auth login` của môi trường."""
    from anthropic import AsyncAnthropic           # import lười: chỉ cần khi chọn provider anthropic
    loop = asyncio.get_running_loop()
    k = (id(loop), api_key, auth_token, base_url)
    c = _anthropic_clients.get(k)
    if c is None:
        _anthropic_clients.clear()
        c = AsyncAnthropic(api_key=api_key, auth_token=auth_token, base_url=base_url, timeout=120.0)
        _anthropic_clients[k] = c
    return c


# model có server-side fallback khi bị từ chối (refusal): chạy lại cùng request trên model dự phòng
_FALLBACK_MODELS = ("claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-1", "claude-fable-5-2")


async def _anthropic_stream(cfg: dict, msgs: list[dict], model: str, max_tokens: int) -> AsyncIterator[str]:
    import anthropic
    system, rest = _split_system(msgs)
    if not rest:
        raise GatewayError("LLM: không có tin nhắn user", 400, "llm_error")
    kw: dict = {"model": model, "messages": rest,
                # thinking (adaptive) tính vào max_tokens: chừa chỗ để câu trả lời ngắn không bị cắt cụt
                "max_tokens": max(max_tokens, 2048), "output_config": {"effort": cfg.get("effort") or "low"}}
    if system:
        kw["system"] = system
    if cfg.get("fallbacks", True) and model in _FALLBACK_MODELS:
        kw.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    token = cfg.get("auth") == "access_token"
    client = _anthropic_client(None if token else cfg.get("api_key"), cfg.get("auth_token") if token else None, cfg.get("base_url"))
    try:
        async with client.beta.messages.stream(**kw) as stream:
            async for text in stream.text_stream:
                if text:
                    yield text
            final = await stream.get_final_message()
        if final.stop_reason == "refusal":
            log.warning("Claude %s từ chối trả lời (%s)", model, getattr(final.stop_details, "category", None))
    except anthropic.AuthenticationError as e:
        raise GatewayError("Anthropic: API key / access token sai, hết hạn hoặc chưa đặt (Cài đặt → LLM)",
                           502, "llm_auth", "server_error") from e
    except anthropic.PermissionDeniedError as e:
        raise GatewayError(f"Anthropic: không có quyền dùng {model}", 502, "llm_auth", "server_error") from e
    except anthropic.NotFoundError as e:
        raise GatewayError(f"Anthropic: không có model '{model}'", 502, "llm_error", "server_error") from e
    except anthropic.RateLimitError as e:
        raise GatewayError("Anthropic: vượt giới hạn tốc độ, thử lại sau", 503, "llm_rate_limited", "server_error") from e
    except anthropic.APIStatusError as e:
        raise GatewayError(f"Anthropic: HTTP {e.status_code} {str(e)[:200]}", 502, "llm_error", "server_error") from e
    except anthropic.APIConnectionError as e:
        raise GatewayError(f"Anthropic không phản hồi ({type(e).__name__})", 503, "llm_unavailable", "server_error") from e
    except anthropic.AnthropicError as e:            # thiếu credential (không có key lẫn ANTHROPIC_API_KEY)…
        raise GatewayError(f"Anthropic: {e}"[:300], 502, "llm_auth", "server_error") from e


async def _openai_stream(cfg: dict, msgs: list[dict], name: str, max_tokens: int, start_hint: str | None) -> AsyncIterator[str]:
    base = (cfg.get("base_url") or "http://127.0.0.1:11435/v1").rstrip("/")
    if "qwen3" in name.lower():
        for m in reversed(msgs):
            if m.get("role") == "user":
                if "/no_think" not in str(m.get("content", "")):
                    m["content"] = f"{m.get('content', '')} /no_think"
                break
    body = {"model": name, "messages": msgs, "stream": True, "max_tokens": max_tokens, "temperature": 0.6}
    headers = {"Authorization": f"Bearer {cfg['api_key']}"} if cfg.get("api_key") else None
    try:
        async with client().stream("POST", f"{base}/chat/completions", json=body, headers=headers) as r:
            if r.status_code in (401, 403):
                raise GatewayError(f"LLM {name}: API key sai hoặc thiếu (HTTP {r.status_code})", 502, "llm_auth", "server_error")
            if r.status_code != 200:
                raise GatewayError(f"LLM {name}: HTTP {r.status_code} {(await r.aread()).decode('utf-8', 'replace')[:200]}",
                                   502, "llm_error", "server_error")
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    delta = json.loads(data)["choices"][0].get("delta", {}).get("content") or ""
                except (ValueError, KeyError, IndexError):
                    continue
                if delta:
                    yield delta
    except (httpx.TransportError, httpx.TimeoutException) as e:
        raise GatewayError(f"LLM không phản hồi ({type(e).__name__}); khởi động: {start_hint or 'docker start ollama-bench'}",
                           503, "llm_unavailable", "server_error") from e


async def llm_stream(messages: list[dict], model: str | None = None, max_tokens: int = 200) -> AsyncIterator[str]:
    """Chat theo provider trong Cài đặt (settings.llm_config): "openai" = server tương thích OpenAI (engines.yaml `llm:`;
    thêm '/no_think' cho Qwen3), "anthropic" = Claude qua Messages API. Lọc <think>…</think>. yield text delta."""
    from .settings import llm_config
    full = llm_config()
    prov = full["provider"]
    cfg = full[prov]
    name = model or cfg.get("model", "")
    msgs = [dict(m) for m in messages]
    if not msgs or msgs[0].get("role") != "system":
        if full.get("system"):
            msgs.insert(0, {"role": "system", "content": full["system"]})
    src = (_anthropic_stream(cfg, msgs, name, max_tokens) if prov == "anthropic"
           else _openai_stream(cfg, msgs, name, max_tokens, full.get("start")))
    flt = _ThinkFilter()
    async with job("llm", name, str(msgs[-1].get("content", ""))[:80]) as j:
        j["provider"] = prov
        n, t0 = 0, time.perf_counter()
        try:
            async for delta in src:
                out = flt.feed(delta)
                if out:
                    if n == 0:
                        j["ttfb_ms"] = round((time.perf_counter() - t0) * 1000)
                    n += 1
                    yield out
        finally:
            await src.aclose()
        tail = flt.flush()
        if tail:
            yield tail
        j["deltas"] = n
