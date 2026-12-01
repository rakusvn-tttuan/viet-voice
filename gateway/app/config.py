"""Cấu hình gateway: ROOT, đọc lại engines.yaml khi mtime đổi."""
from __future__ import annotations

import os
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # gốc repo (…/viet-voice)
GATEWAY_DIR = ROOT / "gateway"
REGISTRY_FILE = Path(os.environ.get("VV_ENGINES", ROOT / "engines.yaml"))
UI_DIR = ROOT / "ui"
VOICES_DIR = ROOT / "voices"
CACHE_DIR = Path(os.environ.get("VV_CACHE", ROOT / ".cache"))
TTS_CACHE_DIR = CACHE_DIR / "tts"
LOGS_DIR = GATEWAY_DIR / "logs"                      # supervisor ghi log tại đây (admin tail); không chung với hub cũ
TESTSET_DIR = ROOT / "stt-testset"
BASH = os.environ.get("VV_BASH", "C:/Program Files/Git/bin/bash.exe")

MAX_CHARS = int(os.environ.get("VV_MAX_CHARS", "200"))


def commercial_mode() -> bool:
    """VV_COMMERCIAL=1 → từ chối engine có license chứa 'NC'."""
    return os.environ.get("VV_COMMERCIAL", "") in ("1", "true", "yes")


_lock = threading.Lock()
_cached: tuple[float, "Registry"] | None = None  # noqa: F821


def load_registry():
    """Trả về Registry; đọc lại khi engines.yaml đổi mtime."""
    global _cached
    from .registry import Registry

    mtime = REGISTRY_FILE.stat().st_mtime
    with _lock:
        if _cached is None or _cached[0] != mtime:
            old = _cached[1] if _cached else None
            reg = Registry.from_file(REGISTRY_FILE)
            if old is not None:        # giữ health cache khi nạp lại
                reg.adopt_state(old)
            _cached = (mtime, reg)
        return _cached[1]


def reset_registry_cache() -> None:
    global _cached
    with _lock:
        _cached = None
