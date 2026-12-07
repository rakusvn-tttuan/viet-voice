"""/v1/history (lịch sử chuyển đổi + file), /v1/audit (nhật ký thao tác), và tác vụ nền của chế độ async.

Chế độ async (`async=true` ở /v1/audio/speech và /v1/audio/transcriptions) trả 202 ngay với id lịch sử; client hỏi
GET /v1/history/{id} tới khi status là done | error | cancelled rồi tải GET /v1/history/{id}/output. Không request
nào giữ kết nối lâu, nên không dính giới hạn 100 s của Cloudflare (lỗi 524).
"""
from __future__ import annotations

import asyncio
import logging
import mimetypes
from typing import Awaitable, Callable

from fastapi import APIRouter, Query, Request
from fastapi.responses import FileResponse

from . import history
from .errors import GatewayError

log = logging.getLogger("vv.history")
router = APIRouter()

_tasks: dict[str, asyncio.Task] = {}


def spawn(hid: str, work: Callable[[], Awaitable]) -> None:
    """Chạy `work()` nền cho bản ghi `hid`; lỗi đã được ghi vào bản ghi nên ở đây chỉ nuốt."""
    async def run():
        try:
            await work()
        except asyncio.CancelledError:
            pass
        except Exception as e:     # noqa: BLE001
            log.info("tác vụ %s lỗi: %s", hid, e)

    t = asyncio.create_task(run())
    _tasks[hid] = t
    t.add_done_callback(lambda _: _tasks.pop(hid, None))


async def purge_loop() -> None:
    """Xoá lịch sử cũ hơn VV_HISTORY_DAYS: lúc khởi động rồi mỗi 6 giờ."""
    while True:
        try:
            n = await asyncio.to_thread(history.store().purge, history.keep_days())
            if n:
                log.info("đã xoá %d bản ghi lịch sử cũ", n)
        except asyncio.CancelledError:
            raise
        except Exception:      # noqa: BLE001
            log.exception("dọn lịch sử lỗi")
        await asyncio.sleep(6 * 3600)


def accepted(hid: str, kind: str) -> dict:
    return {"id": hid, "object": f"{kind}.task", "status": "queued", "url": f"/v1/history/{hid}",
            "output_url": f"/v1/history/{hid}/output"}


def _need(hid: str) -> dict:
    rec = history.store().get(hid)
    if rec is None:
        raise GatewayError(f"không có bản ghi '{hid}'", 404, "history_not_found")
    return rec


@router.get("/v1/history")
async def list_history(kind: str | None = Query(None), status: str | None = Query(None), q: str | None = Query(None),
                       before: float | None = Query(None), limit: int = Query(50)):
    rows = history.store().list(kind=kind, status=status, q=q, before=before, limit=limit)
    return {"object": "list", "data": rows, "next_before": rows[-1]["ts"] if len(rows) >= max(1, limit) else None,
            "enabled": history.enabled(), "keep_days": history.keep_days()}


@router.get("/v1/history/{hid}")
async def get_history(hid: str):
    return _need(hid)


def _file(hid: str, which: str, download: bool):
    rec = _need(hid)
    rel = rec.get(f"{which}_file")
    p = history.store().path(rel)
    if p is None:
        raise GatewayError(f"bản ghi '{hid}' không có file {which}", 404, "file_not_found")
    media = "text/plain; charset=utf-8" if p.suffix == ".txt" else (
        "audio/wav" if p.suffix == ".wav" else mimetypes.guess_type(p.name)[0] or "application/octet-stream")
    name = f"{rec['kind']}-{hid}-{which}{p.suffix}"
    return FileResponse(p, media_type=media, filename=name if download else None,
                        content_disposition_type="attachment" if download else "inline")


@router.get("/v1/history/{hid}/input")
async def history_input(hid: str, download: bool = Query(False)):
    return _file(hid, "input", download)


@router.get("/v1/history/{hid}/output")
async def history_output(hid: str, download: bool = Query(False)):
    return _file(hid, "output", download)


@router.post("/v1/history/{hid}/cancel")
async def cancel_history(hid: str, request: Request):
    rec = _need(hid)
    request.state.audit = {"ref": hid}
    t = _tasks.get(hid)
    if rec["status"] in ("queued", "running"):
        if t is not None and not t.done():
            t.cancel()
        history.store().update(hid, status="cancelled", error="người dùng huỷ")
        return {"id": hid, "status": "cancelled"}
    return {"id": hid, "status": rec["status"]}


@router.delete("/v1/history/{hid}")
async def delete_history(hid: str, request: Request):
    request.state.audit = {"ref": hid}
    t = _tasks.get(hid)
    if t is not None and not t.done():
        t.cancel()
    if not history.store().delete(hid):
        raise GatewayError(f"không có bản ghi '{hid}'", 404, "history_not_found")
    return {"id": hid, "object": "history", "deleted": True}


@router.get("/v1/audit")
async def list_audit(action: str | None = Query(None), before: float | None = Query(None), limit: int = Query(100)):
    rows = history.store().list_audit(action=action, before=before, limit=limit)
    return {"object": "list", "data": rows, "next_before": rows[-1]["ts"] if len(rows) >= max(1, limit) else None}
