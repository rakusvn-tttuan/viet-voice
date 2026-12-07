"""Gateway FastAPI :8700 — chạy: cd gateway && .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8700"""
from __future__ import annotations

import logging
import sys

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import admin, api_history, api_openai, api_settings
from .audit import AuditMiddleware
from .config import UI_DIR
from .errors import GatewayError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("vv.main")
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:      # noqa: BLE001
        pass

app = FastAPI(title="viet-voice gateway", version="0.1.0", lifespan=admin.lifespan)


@app.exception_handler(GatewayError)
async def _gateway_error(_: Request, e: GatewayError):
    return JSONResponse(e.body(), status_code=e.status)


@app.exception_handler(RequestValidationError)
async def _validation_error(_: Request, e: RequestValidationError):
    msg = "; ".join(f"{'.'.join(str(p) for p in err['loc'][1:])}: {err['msg']}" for err in e.errors())
    return JSONResponse({"error": {"message": msg or "yêu cầu không hợp lệ", "type": "invalid_request_error",
                                   "code": "invalid_request"}}, status_code=400)


@app.exception_handler(StarletteHTTPException)
async def _http_error(_: Request, e: StarletteHTTPException):
    msg = "không tìm thấy" if e.status_code == 404 else "không đọc được body yêu cầu" if e.status_code == 400 else str(e.detail)
    code = {404: "not_found", 405: "method_not_allowed", 400: "invalid_request"}.get(e.status_code, "http_error")
    return JSONResponse({"error": {"message": msg, "type": "invalid_request_error" if e.status_code < 500 else "server_error",
                                   "code": code}}, status_code=e.status_code)


@app.exception_handler(Exception)
async def _unhandled(_: Request, e: Exception):
    log.exception("lỗi không xử lý")
    return JSONResponse({"error": {"message": f"{type(e).__name__}: {e}", "type": "server_error", "code": "internal_error"}},
                        status_code=500)


app.include_router(api_openai.router)
app.include_router(api_history.router)
app.include_router(api_settings.router)
app.add_middleware(AuditMiddleware)
app.include_router(admin.router)

try:                         # router realtime do agent khác viết; chưa có thì bỏ qua
    from .realtime import router as realtime_router
    app.include_router(realtime_router)
except ImportError as _e:
    log.warning("chưa có app.realtime (%s) → bỏ qua WS /v1/realtime", _e)

if UI_DIR.exists():          # đặt cuối: route API khớp trước
    app.mount("/", StaticFiles(directory=str(UI_DIR), html=True), name="ui")
