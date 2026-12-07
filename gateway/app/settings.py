"""Cài đặt sửa được từ UI, lưu ở VV_DATA/settings.json (quyền 600; không nằm trong git, không trả khoá ra API).

Hiện có khối `llm` cho voice agent và postprocess=llm:
  provider: "openai" (mọi server tương thích OpenAI: Ollama, vLLM, OpenAI…) | "anthropic" (Claude, Messages API)
  system:   lời dặn mặc định (trống = theo engines.yaml)
  openai:   {base_url, model, api_key}           trống = theo engines.yaml `llm:` / biến môi trường VV_LLM_API_KEY
  anthropic:{model, auth, api_key, auth_token, base_url, effort, fallbacks}
             auth = "api_key" (x-api-key / ANTHROPIC_API_KEY) | "access_token" (OAuth Bearer / ANTHROPIC_AUTH_TOKEN)
  Khoá/token trống = lấy từ biến môi trường của server.
"""
from __future__ import annotations

import json
import os
import threading
from copy import deepcopy

from . import history
from .config import load_registry
from .errors import GatewayError

PROVIDERS = ("openai", "anthropic")
ANTHROPIC_DEFAULT_MODEL = "claude-opus-5-5"
ANTHROPIC_MODELS = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5", "claude-fable-5-2"]
EFFORTS = ("low", "medium", "high", "xhigh", "max")
AUTH_MODES = ("api_key", "access_token")
_lock = threading.Lock()


def _path():
    return history.DATA_DIR / "settings.json"


def load() -> dict:
    try:
        return json.loads(_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save(d: dict) -> None:
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    os.replace(tmp, p)


def llm_config() -> dict:
    """Cấu hình LLM thực dùng: settings.json đè engines.yaml `llm:`. Có chứa khoá: chỉ dùng trong gateway."""
    base = load_registry().llm or {}
    s = load().get("llm") or {}
    o, a = s.get("openai") or {}, s.get("anthropic") or {}
    provider = s.get("provider") if s.get("provider") in PROVIDERS else (base.get("provider") or "openai")
    return {
        "provider": provider,
        "system": s.get("system") or base.get("system"),
        "start": base.get("start"), "stop": base.get("stop"),
        "openai": {"base_url": o.get("base_url") or base.get("base_url", "http://127.0.0.1:11435/v1"),
                   "model": o.get("model") or base.get("model", ""),
                   "api_key": o.get("api_key") or os.environ.get("VV_LLM_API_KEY") or None},
        "anthropic": {"model": a.get("model") or base.get("anthropic_model") or ANTHROPIC_DEFAULT_MODEL,
                      "auth": a.get("auth") if a.get("auth") in AUTH_MODES else ("access_token" if a.get("auth_token") else "api_key"),
                      "api_key": a.get("api_key") or None,          # None → SDK đọc ANTHROPIC_API_KEY
                      "auth_token": a.get("auth_token") or None,    # None → SDK đọc ANTHROPIC_AUTH_TOKEN
                      "base_url": a.get("base_url") or None,
                      "effort": a.get("effort") if a.get("effort") in EFFORTS else "low",
                      "fallbacks": a.get("fallbacks", True) is not False},
    }


def _key_info(stored: str | None, env_name: str) -> dict:
    env = os.environ.get(env_name)
    key = stored or env
    return {"api_key_set": bool(key), "api_key_hint": f"…{key[-4:]}" if key and len(key) > 8 else ("…" if key else None),
            "api_key_source": "settings" if stored else ("env" if env else None), "api_key_env": env_name}


def public() -> dict:
    """Dạng trả cho UI: không có khoá, chỉ có gợi ý 4 ký tự cuối và nguồn."""
    s = (load().get("llm") or {})
    cfg = llm_config()
    base = load_registry().llm or {}
    return {"llm": {
        "provider": cfg["provider"], "system": s.get("system") or "",
        "openai": {"base_url": (s.get("openai") or {}).get("base_url", ""), "model": (s.get("openai") or {}).get("model", ""),
                   **_key_info((s.get("openai") or {}).get("api_key"), "VV_LLM_API_KEY")},
        "anthropic": {"model": (s.get("anthropic") or {}).get("model", ""), "base_url": (s.get("anthropic") or {}).get("base_url", ""),
                      "effort": cfg["anthropic"]["effort"], "fallbacks": cfg["anthropic"]["fallbacks"], "auth": cfg["anthropic"]["auth"],
                      **_key_info((s.get("anthropic") or {}).get("api_key"), "ANTHROPIC_API_KEY"),
                      "access_token": _key_info((s.get("anthropic") or {}).get("auth_token"), "ANTHROPIC_AUTH_TOKEN")},
        "effective": {"provider": cfg["provider"], "model": cfg[cfg["provider"]]["model"],
                      "base_url": cfg["openai"]["base_url"] if cfg["provider"] == "openai" else (cfg["anthropic"]["base_url"] or "https://api.anthropic.com")},
        "defaults": {"openai_base_url": base.get("base_url", ""), "openai_model": base.get("model", ""),
                     "anthropic_model": ANTHROPIC_DEFAULT_MODEL, "system": base.get("system", "")},
        "choices": {"providers": list(PROVIDERS), "anthropic_models": ANTHROPIC_MODELS, "efforts": list(EFFORTS),
                    "auth_modes": list(AUTH_MODES)},
    }}


def _clean_str(v, name: str, limit: int = 4000) -> str:
    if not isinstance(v, str):
        raise GatewayError(f"'{name}' phải là chuỗi", 400, "invalid_setting")
    v = v.strip()
    if len(v) > limit:
        raise GatewayError(f"'{name}' dài quá {limit} ký tự", 400, "invalid_setting")
    return v


def update_llm(patch: dict) -> list[str]:
    """Cập nhật một phần. Trường vắng = giữ nguyên; chuỗi rỗng = xoá (về mặc định). Trả danh sách trường đã đổi
    (tên trường, không có giá trị: dùng cho nhật ký thao tác)."""
    if not isinstance(patch, dict):
        raise GatewayError("body phải là object {llm: {...}}", 400, "invalid_setting")
    changed: list[str] = []
    with _lock:
        d = load()
        cur = deepcopy(d.get("llm") or {})
        if "provider" in patch:
            if patch["provider"] not in PROVIDERS:
                raise GatewayError(f"provider phải là {' | '.join(PROVIDERS)}", 400, "invalid_setting")
            cur["provider"] = patch["provider"]
            changed.append("provider")
        if "system" in patch:
            cur["system"] = _clean_str(patch["system"], "system")
            changed.append("system")
        for prov, fields in (("openai", ("base_url", "model", "api_key")),
                             ("anthropic", ("model", "base_url", "api_key", "auth_token", "auth", "effort", "fallbacks"))):
            sub = patch.get(prov)
            if sub is None:
                continue
            if not isinstance(sub, dict):
                raise GatewayError(f"'{prov}' phải là object", 400, "invalid_setting")
            tgt = cur.setdefault(prov, {})
            for f in fields:
                if f not in sub:
                    continue
                v = sub[f]
                if f == "fallbacks":
                    tgt[f] = bool(v)
                elif f == "auth":
                    if v not in AUTH_MODES:
                        raise GatewayError(f"auth phải là {' | '.join(AUTH_MODES)}", 400, "invalid_setting")
                    tgt[f] = v
                elif f == "effort":
                    if v not in EFFORTS:
                        raise GatewayError(f"effort phải là {' | '.join(EFFORTS)}", 400, "invalid_setting")
                    tgt[f] = v
                else:
                    v = _clean_str(v if v is not None else "", f"{prov}.{f}", 400)
                    if f == "base_url" and v and not v.startswith(("http://", "https://")):
                        raise GatewayError(f"{prov}.base_url phải bắt đầu bằng http:// hoặc https://", 400, "invalid_setting")
                    if v:
                        tgt[f] = v
                    else:
                        tgt.pop(f, None)
                changed.append(f"{prov}.{f}")
        d["llm"] = cur
        _save(d)
    return changed
