"""Bật/tắt container engine qua Docker API (chế độ container: compose quản lý worker, không dùng supervisor).

Gateway không mount docker.sock: nó gọi `VV_DOCKER_URL` (service `docker-proxy`, tecnativa/docker-socket-proxy) chỉ
cho phép đọc danh sách container và start/stop. Gateway còn tự giới hạn: chỉ container của project compose
`VV_COMPOSE_PROJECT` mà engine trong registry trỏ tới (trường `container`) cùng các service chúng phụ thuộc
(nhãn `com.docker.compose.depends_on`); không bao giờ đụng tới chính gateway.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from datetime import datetime

import httpx

from .config import load_registry
from .errors import GatewayError

log = logging.getLogger("vv.containers")

PROJECT_LABEL, SERVICE_LABEL, DEPS_LABEL = ("com.docker.compose.project", "com.docker.compose.service",
                                           "com.docker.compose.depends_on")
SELF_SERVICES = {"gateway", "docker-proxy"}
STOP_TIMEOUT_S = 20
_cache: tuple[float, dict] | None = None
_lock = asyncio.Lock()


def docker_url() -> str | None:
    return (os.environ.get("VV_DOCKER_URL") or "").rstrip("/") or None


def enabled() -> bool:
    return docker_url() is not None


def project() -> str:
    return os.environ.get("VV_COMPOSE_PROJECT", "viet-voice")


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=docker_url() or "", timeout=httpx.Timeout(STOP_TIMEOUT_S + 15, connect=3.0))


def engine_services() -> set[str]:
    return {e.container for e in load_registry().engines if e.container}


def _deps(label: str | None) -> list[str]:
    """'wyoming-zip:service_healthy:false,wyoming-gip:service_started:false' → ['wyoming-zip', 'wyoming-gip']."""
    return [p.split(":", 1)[0] for p in (label or "").split(",") if p.strip()]


def _health(status: str) -> str | None:
    for h in ("healthy", "unhealthy", "health: starting"):
        if f"({h})" in status:
            return "starting" if h == "health: starting" else h
    return None


async def _list_raw() -> dict[str, dict]:
    flt = json.dumps({"label": [f"{PROJECT_LABEL}={project()}"]})
    async with _client() as c:
        r = await c.get("/containers/json", params={"all": "1", "filters": flt})
        if r.status_code != 200:
            raise GatewayError(f"docker-proxy trả {r.status_code}: {r.text[:200]}", 502, "docker_error", "server_error")
        out: dict[str, dict] = {}
        for x in r.json():
            labels = x.get("Labels") or {}
            svc = labels.get(SERVICE_LABEL)
            if not svc:
                continue
            info = {"service": svc, "id": x["Id"][:12], "name": (x.get("Names") or ["/" + svc])[0].lstrip("/"),
                    "state": x.get("State"), "status": x.get("Status", ""), "health": _health(x.get("Status", "")),
                    "depends_on": _deps(labels.get(DEPS_LABEL)), "exists": True, "since": None}
            if info["state"] == "running":
                ir = await c.get(f"/containers/{x['Id']}/json")
                if ir.status_code == 200:
                    with_ts = (ir.json().get("State") or {}).get("StartedAt") or ""
                    try:
                        info["since"] = int(datetime.fromisoformat(with_ts[:26].rstrip("Z") + "+00:00").timestamp() * 1000)
                    except ValueError:
                        pass
            out[svc] = info
        return out


async def list_services(max_age: float = 2.0) -> dict[str, dict]:
    """service → trạng thái, chỉ các service được phép điều khiển (engine + phụ thuộc). Service engine chưa tạo
    container (chưa `docker compose up` profile đó) có exists=False."""
    global _cache
    async with _lock:
        if _cache is None or time.monotonic() - _cache[0] > max_age:
            _cache = (time.monotonic(), await _list_raw())
        raw = _cache[1]
    allowed = engine_services()
    for s in list(allowed):
        allowed.update(raw.get(s, {}).get("depends_on", []))
    allowed -= SELF_SERVICES
    out = {}
    for s in sorted(allowed):
        out[s] = raw.get(s) or {"service": s, "exists": False, "state": None, "status": "chưa tạo container",
                                "health": None, "depends_on": [], "since": None}
        out[s]["engine"] = s in engine_services()
    return out


def invalidate() -> None:
    global _cache
    _cache = None


async def _post(info: dict, action: str) -> None:
    params = {"t": str(STOP_TIMEOUT_S)} if action == "stop" else None
    async with _client() as c:
        r = await c.post(f"/containers/{info['id']}/{action}", params=params)
    if r.status_code not in (204, 304):
        raise GatewayError(f"không {action} được container {info['service']}: {r.status_code} {r.text[:200]}",
                           502, "docker_error", "server_error")


async def control(service: str, action: str) -> dict:
    """start: bật các service phụ thuộc trước (không chờ healthy). stop: chỉ service đó (phụ thuộc có thể đang
    phục vụ engine khác, ví dụ wyoming-zip cho NghiTTS)."""
    svcs = await list_services(max_age=0)
    info = svcs.get(service)
    if info is None:
        raise GatewayError(f"container '{service}' không thuộc engine nào của gateway", 403, "container_not_allowed")
    if not info["exists"]:
        raise GatewayError(f"chưa có container '{service}': chạy `docker compose --profile full up -d {service}` "
                           "trong containers/ trước", 409, "container_missing")
    done: list[str] = []
    try:
        if action == "start":
            for dep in info["depends_on"]:
                d = svcs.get(dep)
                if d and d["exists"] and d["state"] != "running":
                    await _post(d, "start")
                    done.append(dep)
            if info["state"] != "running":
                await _post(info, "start")
                done.append(service)
            return {"started": done, "container": service}
        if info["state"] == "running":
            await _post(info, "stop")
            done.append(service)
        return {"stopped": done, "container": service}
    finally:
        invalidate()
        log.info("container %s %s: %s", service, action, done)


async def service_for(kind_id: str) -> str | None:
    """id engine | tên worker STT (onnx, torch, …) | tên service → service container; None nếu không phải container."""
    reg = load_registry()
    e = reg.by_id.get(kind_id)
    if e is not None and e.container:
        return e.container
    for x in reg.of_kind("stt"):
        if x.worker == kind_id and x.container:
            return x.container
    return kind_id if kind_id in (await list_services()) else None
