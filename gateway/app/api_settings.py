"""/v1/settings: cài đặt sửa từ UI (hiện là LLM của voice agent). Cần mã quản trị khi đặt VV_ADMIN_TOKEN."""
from __future__ import annotations

import time

from fastapi import APIRouter, Request

from . import services, settings
from .admin import require_admin
from .errors import GatewayError

router = APIRouter()


@router.get("/v1/settings")
async def get_settings(request: Request):
    require_admin(request)
    return settings.public()


@router.put("/v1/settings")
async def put_settings(request: Request):
    require_admin(request)
    try:
        body = await request.json()
    except ValueError as e:
        raise GatewayError("body phải là JSON", 400, "invalid_request") from e
    changed = settings.update_llm((body or {}).get("llm", {})) if isinstance(body, dict) else settings.update_llm(body)
    request.state.audit = {"detail": {"changed": ",".join(changed)}}     # tên trường, không ghi giá trị/khoá
    return settings.public()


@router.post("/v1/settings/llm/test")
async def test_llm(request: Request):
    """Gửi một câu ngắn tới LLM đang chọn (tốn vài token), trả lời + thời gian."""
    require_admin(request)
    cfg = settings.llm_config()
    t0, first, text = time.perf_counter(), None, ""
    try:
        async for d in services.llm_stream([{"role": "user", "content": "Chào bạn, hãy giới thiệu bản thân trong một câu."}]):
            first = first if first is not None else (time.perf_counter() - t0) * 1000
            text += d
    except GatewayError as e:
        return {"ok": False, "provider": cfg["provider"], "model": cfg[cfg["provider"]]["model"], "error": e.message, "code": e.code}
    return {"ok": bool(text.strip()), "provider": cfg["provider"], "model": cfg[cfg["provider"]]["model"], "text": text.strip(),
            "ttfb_ms": round(first) if first is not None else None, "ms": round((time.perf_counter() - t0) * 1000)}
