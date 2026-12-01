"""Voice activity detection: Silero VAD (ONNX, CPU) with an energy-based fallback.

Interface (docs/gateway-internals.md):
    vad = Vad(...)
    for kind, t_ms, seg in vad.feed(float32_16k): ...   # "start" | "end"
    vad.current_segment()                               # audio of the utterance in progress

Extras beyond the contract (owned by realtime): ``force_end()`` (client commit), ``backend`` name,
``in_speech``, ``now_ms()``. An ``("end", t_ms, None)`` event means the utterance had less than
``min_speech_ms`` of speech and was discarded - consumers must ignore its audio.
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
from pathlib import Path

import numpy as np

log = logging.getLogger("vv.vad")

SR = 16000
FRAME = 512                      # Silero v5 frame at 16 kHz (32 ms)
CONTEXT = 64                     # samples of left context the v5 model expects
FRAME_MS = FRAME * 1000 // SR

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(os.environ.get("VV_MODEL_DIR", ROOT / ".cache" / "models"))
MODEL_PATH = MODEL_DIR / "silero_vad.onnx"
MODEL_URLS = [
    "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx",
    "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx",
]
MODEL_MIN_BYTES = 1_500_000      # v5 is ~2.2 MB
MODEL_MAX_BYTES = 4_000_000
# Known-good sha256 of the v5 file (an unknown hash only logs a warning).
MODEL_SHA256 = {"f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"}

_session_lock = threading.Lock()
_session = None                  # shared onnxruntime session (stateless; per-Vad state is passed in)
_session_failed = False


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _model_ok(p: Path) -> bool:
    return p.is_file() and MODEL_MIN_BYTES <= p.stat().st_size <= MODEL_MAX_BYTES


def ensure_model() -> Path | None:
    """Return the path of silero_vad.onnx, downloading it once (TLS verified). None on failure."""
    if _model_ok(MODEL_PATH):
        return MODEL_PATH
    try:
        import httpx
    except ImportError:
        return None
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tmp = MODEL_PATH.with_suffix(".part")
    for url in MODEL_URLS:
        try:
            with httpx.stream("GET", url, follow_redirects=True, timeout=60) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for b in r.iter_bytes():
                        f.write(b)
            if not _model_ok(tmp):
                log.warning("silero download from %s has odd size %s", url, tmp.stat().st_size)
                tmp.unlink(missing_ok=True)
                continue
            digest = _sha256(tmp)
            if digest not in MODEL_SHA256:
                log.warning("silero_vad.onnx sha256 %s not in the known list - using it anyway", digest)
            tmp.replace(MODEL_PATH)
            return MODEL_PATH
        except Exception as e:  # network, TLS, filter page...
            log.warning("silero download failed from %s: %s", url, e)
    return None


def _get_session():
    global _session, _session_failed
    if _session is not None or _session_failed:
        return _session
    with _session_lock:
        if _session is not None or _session_failed:
            return _session
        try:
            import onnxruntime as ort
            path = ensure_model()
            if path is None:
                raise RuntimeError("silero_vad.onnx not available")
            so = ort.SessionOptions()
            so.inter_op_num_threads = 1
            so.intra_op_num_threads = 1
            so.log_severity_level = 3
            sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
            names = {i.name for i in sess.get_inputs()}
            if names != {"input", "state", "sr"}:
                raise RuntimeError(f"unexpected silero inputs {names} (need the v5 model)")
            _session = sess
        except Exception as e:
            _session_failed = True
            log.warning("Silero VAD unavailable (%s) - falling back to the energy VAD", e)
    return _session


class _SileroBackend:
    name = "silero"

    def __init__(self, sess):
        self.sess = sess
        self.reset()

    def reset(self):
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.ctx = np.zeros((1, CONTEXT), dtype=np.float32)
        self.sr = np.array(SR, dtype=np.int64)

    def prob(self, frame: np.ndarray) -> float:
        x = np.concatenate([self.ctx, frame[None, :]], axis=1)
        out, self.state = self.sess.run(None, {"input": x, "state": self.state, "sr": self.sr})
        self.ctx = x[:, -CONTEXT:]
        return float(out[0, 0])


class _EnergyBackend:
    """RMS vs an adaptive noise floor. Output is a pseudo-probability so thresholds keep their meaning."""
    name = "energy"
    ABS_MIN = 0.006              # below this RMS (~ -44 dBFS) it is never speech

    def __init__(self):
        self.reset()

    def reset(self):
        self.floor = 0.003

    def prob(self, frame: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(frame * frame))) + 1e-9
        ratio = rms / max(self.floor, 1e-4)
        p = 0.0 if rms < self.ABS_MIN else float(np.clip((ratio - 2.0) / 2.0, 0.0, 1.0))
        if p < 0.3:              # learn the floor only from non-speech frames (fast down, slow up)
            self.floor = 0.97 * self.floor + 0.03 * rms if rms > self.floor else 0.8 * self.floor + 0.2 * rms
        return p


class Vad:
    def __init__(self, sample_rate: int = 16000, threshold: float = 0.5,
                 silence_ms: int = 600, prefix_ms: int = 300, min_speech_ms: int = 250,
                 max_speech_ms: int = 25000, backend: str | None = None):
        if sample_rate != SR:
            raise ValueError("Vad expects 16 kHz audio; resample first")
        self.threshold = float(threshold)
        self.neg_threshold = max(0.05, self.threshold - 0.15)
        self.silence_frames = max(1, round(silence_ms / FRAME_MS))
        self.prefix_frames = max(0, round(prefix_ms / FRAME_MS))
        self.min_speech_ms = min_speech_ms
        self.max_frames = max(1, round(max_speech_ms / FRAME_MS))
        self.start_frames = 3    # consecutive speech frames (~96 ms) before "start" fires
        sess = None if backend == "energy" else _get_session()
        self._be = _SileroBackend(sess) if sess is not None else _EnergyBackend()
        self.backend = self._be.name
        self.reset()

    # -- state ---------------------------------------------------------------------------
    def reset(self):
        self._be.reset()
        self._buf = np.zeros(0, dtype=np.float32)       # partial-frame carry-over
        self._n = 0                                     # frames consumed so far
        self._pre: list[np.ndarray] = []                # the last prefix_frames idle frames
        self._cand: list[np.ndarray] = []               # speech-looking frames before "start" fires
        self._seg: list[np.ndarray] | None = None       # frames of the utterance in progress
        self._sil = 0
        self._speech_frames = 0
        self._idle = 0

    @property
    def in_speech(self) -> bool:
        return self._seg is not None

    @property
    def trailing_silence_ms(self) -> int:
        """Silence at the tail of the utterance in progress (0 when idle)."""
        return self._sil * FRAME_MS if self._seg is not None else 0

    def now_ms(self) -> int:
        return self._n * FRAME_MS

    def current_segment(self) -> np.ndarray | None:
        if self._seg is None:
            return None
        return np.concatenate(self._seg)

    # -- main ----------------------------------------------------------------------------
    def feed(self, pcm: np.ndarray) -> list[tuple[str, int, np.ndarray | None]]:
        pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if self._buf.size:
            pcm = np.concatenate([self._buf, pcm])
        events: list[tuple[str, int, np.ndarray | None]] = []
        n_full = pcm.size // FRAME
        for i in range(n_full):
            self._frame(pcm[i * FRAME:(i + 1) * FRAME], events)
        self._buf = pcm[n_full * FRAME:].copy()
        return events

    def force_end(self) -> tuple[str, int, np.ndarray | None] | None:
        """Close the utterance in progress now (client commit). Returns the "end" event or None."""
        if self._seg is None:
            return None
        return self._close(self._n * FRAME_MS)

    def _frame(self, fr: np.ndarray, ev: list):
        p = self._be.prob(fr)
        self._n += 1
        if self._seg is None:
            if p >= self.threshold:
                self._cand.append(fr)
                if len(self._cand) >= self.start_frames:
                    onset = self._n - len(self._cand)
                    self._seg = self._pre + self._cand
                    self._speech_frames = len(self._cand)
                    self._sil = 0
                    self._cand = []
                    self._pre = []
                    self._idle = 0
                    ev.append(("start", onset * FRAME_MS, None))
                return
            # not speech: a broken candidate run becomes prefix material
            if self._cand:
                self._pre.extend(self._cand)
                self._cand = []
            self._pre.append(fr)
            if len(self._pre) > self.prefix_frames:
                del self._pre[: len(self._pre) - self.prefix_frames]
            self._idle += 1
            if self._idle * FRAME_MS >= 5000:           # keep the recurrent state from drifting in long silences
                self._be.reset()
                self._idle = 0
            return
        # inside an utterance
        self._seg.append(fr)
        if p >= self.threshold:
            self._sil = 0
            self._speech_frames += 1
        elif p < self.neg_threshold:
            self._sil += 1
        # between neg_threshold and threshold: neither extends the speech nor counts as silence
        if self._sil >= self.silence_frames or len(self._seg) >= self.max_frames:
            ev.append(self._close(self._n * FRAME_MS))

    def _close(self, t_ms: int) -> tuple[str, int, np.ndarray | None]:
        seg = self._seg or []
        speech_ms = self._speech_frames * FRAME_MS
        # keep only a short silent tail so STT does not decode a second of nothing
        trim = max(0, self._sil - 4)
        if 0 < trim < len(seg):
            seg = seg[: len(seg) - trim]
        self._seg = None
        self._sil = 0
        self._speech_frames = 0
        self._pre = []
        self._cand = []
        if speech_ms < self.min_speech_ms:
            return ("end", t_ms, None)
        return ("end", t_ms, np.concatenate(seg))
