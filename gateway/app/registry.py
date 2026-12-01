"""Registry engine (engines.yaml): manifest, alias, fallback, health cache."""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from dataclasses import dataclass, field, fields
from pathlib import Path

import httpx
import yaml

from .config import commercial_mode
from .errors import GatewayError

log = logging.getLogger("vv.registry")

HEALTH_TTL = 2.0
DOWN_TTL = 5.0          # engine vừa lỗi khi gọi → coi là offline trong khoảng này

# tên model OpenAI phổ biến → alias của ta
OPENAI_ALIASES = {
    "tts-1": "tts-fast", "tts-1-hd": "tts-quality", "gpt-4o-mini-tts": "tts-fast",
    "whisper-1": "stt-fast", "gpt-4o-transcribe": "stt-accurate", "gpt-4o-mini-transcribe": "stt-fast",
    "tts": "tts-fast", "stt": "stt-fast",
}
# alias → (kind, tag cần có; None = chỉ lấy theo rtf)
ALIASES: dict[str, tuple[str, str | None]] = {
    "tts-fast": ("tts", None), "tts-quality": ("tts", "quality"), "tts-default": ("tts", "default-tts"),
    "tts-batch": ("tts", "batch"),
    "stt-fast": ("stt", None), "stt-accurate": ("stt", "accurate"), "stt-default": ("stt", "default-stt"),
}


@dataclass
class Engine:
    id: str
    kind: str
    name: str = ""
    url: str = ""
    engine: str | None = None
    sample_rate: int = 22050
    stream: str = "none"
    realtime: bool = False
    rtf_cpu: float | None = None
    clone: bool = False
    voices: str | list = "dynamic"
    license: str = ""
    start: str | None = None
    stop: str | None = None
    container: str | None = None
    worker: str | None = None
    tags: list = field(default_factory=list)

    @property
    def nc(self) -> bool:
        return "NC" in (self.license or "").upper()

    def manifest(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


class Registry:
    def __init__(self, engines: list[Engine], workers: dict | None = None, llm: dict | None = None):
        self.engines = engines
        self.by_id = {e.id: e for e in engines}
        self.workers = workers or {}
        self.llm = llm or {}
        self._health: dict[str, tuple[float, bool]] = {}
        self._down: dict[str, float] = {}
        self._lock = threading.Lock()
        self._client = httpx.Client(timeout=httpx.Timeout(1.2, connect=0.6))

    # ---- nạp ----
    @classmethod
    def from_file(cls, path: Path) -> "Registry":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        names = {f.name for f in fields(Engine)}
        engines = []
        for m in raw.get("engines", []):
            engines.append(Engine(**{k: v for k, v in m.items() if k in names}))
        return cls(engines, raw.get("workers"), raw.get("llm"))

    def adopt_state(self, old: "Registry") -> None:
        self._health, self._down = dict(old._health), dict(old._down)

    # ---- tra cứu ----
    def get(self, engine_id: str) -> Engine:
        try:
            return self.by_id[engine_id]
        except KeyError:
            raise GatewayError(f"model '{engine_id}' không tồn tại", 404, "model_not_found") from None

    def of_kind(self, kind: str) -> list[Engine]:
        return [e for e in self.engines if e.kind == kind]

    # ---- health ----
    def mark_down(self, engine: Engine | str) -> None:
        eid = engine if isinstance(engine, str) else engine.id
        with self._lock:
            self._down[eid] = time.monotonic()
            self._health.pop(eid, None)

    def health(self, engine: Engine) -> bool:
        now = time.monotonic()
        with self._lock:
            if now - self._down.get(engine.id, -1e9) < DOWN_TTL:
                return False
            hit = self._health.get(engine.id)
            if hit and now - hit[0] < HEALTH_TTL:
                return hit[1]
        ok = self._probe(engine)
        with self._lock:
            self._health[engine.id] = (time.monotonic(), ok)
        return ok

    def _probe(self, engine: Engine) -> bool:
        try:
            r = self._client.get(engine.url.rstrip("/") + "/health")
        except httpx.HTTPError:
            return False
        if r.status_code != 200:
            return False
        if engine.kind == "stt" and engine.engine:
            try:
                names = r.json().get("engines")
            except Exception:
                names = None
            if isinstance(names, list) and engine.engine not in names:
                return False
        return True

    async def ahealth(self, engine: Engine) -> bool:
        return await asyncio.to_thread(self.health, engine)

    # ---- chọn engine ----
    def _allowed(self, e: Engine) -> bool:
        return not (commercial_mode() and e.nc)

    def _fastest(self, kind: str, realtime: bool, tag: str | None = None, exclude: str | None = None,
                 online_only: bool = True) -> Engine | None:
        cands = [e for e in self.of_kind(kind) if self._allowed(e) and e.id != exclude]
        if tag:
            cands = [e for e in cands if tag in e.tags]
        elif realtime:
            cands = [e for e in cands if e.realtime]
        cands.sort(key=lambda e: (e.rtf_cpu if e.rtf_cpu is not None else 99.0))
        for e in cands:
            if not online_only or self.health(e):
                return e
        return None

    def fallback(self, kind: str, failed: Engine | str | None = None) -> Engine | None:
        """Engine cùng loại, realtime, nhanh nhất đang online (khác engine vừa lỗi)."""
        fid = failed if isinstance(failed, str) or failed is None else failed.id
        return self._fastest(kind, True, exclude=fid)

    def resolve(self, model: str | None, kind: str, realtime: bool = False) -> Engine:
        """model: id engine, alias (`tts-fast`…), tên OpenAI hoặc None (= mặc định).
        Engine yêu cầu offline → fallback sang engine realtime nhanh nhất cùng loại."""
        name = (model or "").strip()
        name = OPENAI_ALIASES.get(name, name) if name else ""
        if name in ("", "default"):
            name = f"{kind}-default"
        if name in ALIASES:
            akind, tag = ALIASES[name]
            if akind != kind:
                raise GatewayError(f"model '{model}' là loại {akind}, không phải {kind}", 400, "model_kind_mismatch")
            e = (self._fastest(kind, realtime, tag) or self._fastest(kind, True)
                 or self._fastest(kind, False))
            if e is None:
                raise GatewayError(f"không có engine {kind} nào đang chạy", 503, "no_engine_online", "server_error")
            return e
        e = self.get(name)
        if e.kind != kind:
            raise GatewayError(f"model '{name}' là loại {e.kind}, không phải {kind}", 400, "model_kind_mismatch")
        if not self._allowed(e):
            raise GatewayError(f"engine '{name}' có license phi thương mại ({e.license}); VV_COMMERCIAL=1 đang bật",
                               403, "license_blocked")
        if realtime and not e.realtime:
            fb = self._fastest(kind, True)
            if fb:
                log.info("realtime: %s không đủ nhanh, dùng %s", e.id, fb.id)
                return fb
        if self.health(e):
            return e
        fb = self.fallback(kind, e)
        if fb:
            log.warning("engine %s offline → dự phòng %s", e.id, fb.id)
            return fb
        return e   # không còn gì: để lời gọi báo lỗi kết nối rõ ràng
