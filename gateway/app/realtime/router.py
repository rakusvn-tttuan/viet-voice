from __future__ import annotations

import logging

from fastapi import APIRouter, WebSocket

from .session import Session

log = logging.getLogger("vv.realtime")
router = APIRouter()


@router.websocket("/v1/realtime")
async def realtime(ws: WebSocket):
    """Query (optional): mode, stt_model, tts_model, voice, llm_model - same fields as session.update."""
    offered = ws.scope.get("subprotocols") or []
    await ws.accept(subprotocol="realtime" if "realtime" in offered else None)
    q = ws.query_params
    initial = {k: q[k] for k in ("mode", "stt_model", "tts_model", "voice", "llm_model") if q.get(k)}
    await Session(ws, **initial).run()
