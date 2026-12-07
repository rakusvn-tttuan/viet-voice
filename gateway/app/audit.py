"""Nhật ký thao tác: middleware ASGI ghi mọi request thay đổi trạng thái (POST/PUT/PATCH/DELETE) và phiên WS
vào bảng `audit` (app/history.py). GET không ghi (dashboard/polling gọi liên tục).

Endpoint gắn thêm thông tin qua `request.state.audit = {"ref": <history id>, "detail": {...}}`.
"""
from __future__ import annotations

import logging
import re
import time

from . import history

log = logging.getLogger("vv.audit")

_ACTIONS = [
    ("POST", re.compile(r"^/v1/audio/speech$"), "tts"),
    ("POST", re.compile(r"^/v1/audio/transcriptions$"), "stt"),
    ("POST", re.compile(r"^/v1/voices$"), "voice.create"),
    ("DELETE", re.compile(r"^/v1/voices/"), "voice.delete"),
    ("POST", re.compile(r"^/v1/engines/[^/]+/start$"), "engine.start"),
    ("POST", re.compile(r"^/v1/engines/[^/]+/stop$"), "engine.stop"),
    ("POST", re.compile(r"^/v1/history/[^/]+/cancel$"), "history.cancel"),
    ("DELETE", re.compile(r"^/v1/history/"), "history.delete"),
    ("PUT", re.compile(r"^/v1/settings$"), "settings.update"),
    ("POST", re.compile(r"^/v1/settings/llm/test$"), "settings.llm_test"),
    ("WS", re.compile(r"^/v1/realtime"), "realtime"),
]
_SKIP = ("GET", "HEAD", "OPTIONS")


def action_of(method: str, path: str) -> str:
    for m, rx, name in _ACTIONS:
        if m == method and rx.search(path):
            return name
    return f"{method.lower()} {path}"


class AuditMiddleware:
    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        method = "WS" if scope["type"] == "websocket" else scope["method"]
        if method in _SKIP:
            return await self.app(scope, receive, send)
        if not isinstance(scope.get("state"), dict):
            scope["state"] = {}
        t0, status = time.perf_counter(), {"code": None}

        async def send_w(msg):
            t = msg["type"]
            if t == "http.response.start":
                status["code"] = msg["status"]
            elif t == "websocket.accept":
                status["code"] = 101
            elif t == "websocket.close" and status["code"] is None:
                status["code"] = 403
            await send(msg)

        try:
            await self.app(scope, receive, send_w)
        except BaseException:
            status["code"] = status["code"] or 500
            raise
        finally:
            self._write(scope, method, status["code"], t0)

    @staticmethod
    def _write(scope, method: str, code, t0: float) -> None:
        headers = {k.decode("latin-1").lower(): v.decode("utf-8", "replace") for k, v in scope.get("headers") or []}
        extra = scope["state"].get("audit") or {}
        path = scope.get("path", "")
        try:
            history.store().audit(client=history.client_of(headers, scope.get("client")), ua=headers.get("user-agent", "")[:200],
                                  method=method, path=path, action=action_of(method, path), status=code,
                                  ms=round((time.perf_counter() - t0) * 1000), ref=extra.get("ref"), detail=extra.get("detail"))
        except Exception as e:     # noqa: BLE001 - nhật ký lỗi không được làm hỏng request
            log.warning("không ghi được nhật ký thao tác: %s", e)
