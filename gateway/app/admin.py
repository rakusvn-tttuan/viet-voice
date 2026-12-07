"""Quản trị: /health, /v1/engines (+ start/stop), /events (SSE), /api/testset, /files/…, supervisor tiến trình.

Port từ hub/server.mjs: gateway tự bật/tắt worker TTS/STT (tiến trình con), đẩy trạng thái qua SSE:
  status  – engine/worker online, đang chạy do gateway bật hay không (gửi khi thay đổi)
  metrics – CPU/RAM máy + RAM theo cổng + trạng thái docker + hàng đợi (mỗi TICK giây, chỉ khi có client)
  log     – dòng mới của gateway/logs/*.log
  job     – mỗi request TTS/STT/LLM (services.job)
"""
from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import psutil
from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, StreamingResponse

from . import containers, services, settings
from .config import BASH, LOGS_DIR, ROOT, TESTSET_DIR, load_registry
from .errors import GatewayError
from .events import bus
from .registry import Engine

log = logging.getLogger("vv.admin")
router = APIRouter()

TICK = 2.0
START_TIME = time.time()
CHILD_ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1",
             "UV_CACHE_DIR": "/home/tuan/workspace/viet-voice/.uv-cache", "HF_HOME": "/home/tuan/workspace/viet-voice/.hf-cache",
             "TORCH_HOME": "/home/tuan/workspace/viet-voice/.torch-cache", "PIP_CACHE_DIR": "/home/tuan/workspace/viet-voice/.pip-cache"}
SAMPLE_SKIP = {"repo", ".venv", "venv", "data", "rt", "node_modules", ".git", "raw", "cache", "ffbin"}
SAMPLE_DIR_OVERRIDE = {"nghitts": "wyoming"}      # engine có `start` nằm ở hub/ → thư mục mẫu riêng
STT_SERVER = ROOT / "workers" / "stt_serve.py"


# ---------------------------------------------------------------- supervisor
class Supervisor:
    """Tiến trình con do gateway bật. key = `tts-<id>` | `stt-<worker>`."""

    def __init__(self) -> None:
        self.procs: dict[str, tuple[subprocess.Popen, float]] = {}

    def managed(self, key: str) -> bool:
        p = self.procs.get(key)
        if p and p[0].poll() is not None:
            self.procs.pop(key, None)
            return False
        return p is not None

    def since(self, key: str) -> float | None:
        p = self.procs.get(key)
        return int(p[1] * 1000) if p and self.managed(key) else None

    def start(self, key: str, argv: list[str] | str, shell: bool = False) -> dict:
        if self.managed(key):
            return {"already": True}
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        log_f = open(LOGS_DIR / f"{key}.log", "ab")
        cmd = [BASH, "-c", argv] if shell else argv
        flags = 0
        if sys.platform == "win32":
            flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        p = subprocess.Popen(cmd, cwd=str(ROOT), env=CHILD_ENV, stdin=subprocess.DEVNULL, stdout=log_f,
                             stderr=subprocess.STDOUT, creationflags=flags)
        self.procs[key] = (p, time.time())
        log.info("đã bật %s (pid %s)", key, p.pid)
        return {"pid": p.pid}

    @staticmethod
    def _kill_tree(pid: int) -> None:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True)
        else:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(os.getpgid(pid), 15)

    def stop(self, key: str, port: int | None = None) -> dict:
        p = self.procs.pop(key, None)
        if p:
            self._kill_tree(p[0].pid)
            return {"stopped": p[0].pid}
        pid = _pid_on_port(port) if port else None      # bật từ lần chạy trước / bằng tay: dừng tiến trình nghe cổng
        if not pid:
            return {"running": False}
        self._kill_tree(pid)
        return {"stopped": pid}

    def stop_all(self) -> None:
        for key in list(self.procs):
            self.stop(key)


sup = Supervisor()


def _pid_on_port(port: int) -> int | None:
    try:
        for c in psutil.net_connections(kind="tcp"):
            if c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.port == port and c.pid:
                return c.pid
    except (psutil.Error, OSError):
        pass
    return None


def _port_of(url: str | None) -> int | None:
    from urllib.parse import urlparse
    try:
        return urlparse(url or "").port
    except ValueError:
        return None


def _script_ok(cmd: str | None) -> bool:
    return bool(cmd) and (ROOT / cmd.split()[0]).exists()


async def _run_sh(cmd: str, timeout: float = 60.0) -> None:
    def run():
        subprocess.run([BASH, "-c", cmd], cwd=str(ROOT), env=CHILD_ENV, capture_output=True, timeout=timeout)
    await asyncio.to_thread(run)


# ---------------------------------------------------------------- trạng thái
_samples_cache: dict[str, tuple[float, list[str]]] = {}


def list_wavs(rel: str) -> list[str]:
    hit = _samples_cache.get(rel)
    if hit and time.time() - hit[0] < 30:
        return hit[1]
    out: list[str] = []

    def walk(d: Path, depth: int) -> None:
        if depth > 4 or not d.exists():
            return
        try:
            entries = sorted(d.iterdir())
        except OSError:
            return
        for p in entries:
            if p.is_dir():
                if p.name not in SAMPLE_SKIP and not p.name.startswith(("venv", ".")):
                    walk(p, depth + 1)
            elif p.suffix.lower() == ".wav":
                out.append(p.relative_to(ROOT).as_posix())

    walk(ROOT / rel, 0)
    _samples_cache[rel] = (time.time(), out)
    return out


def _samples_dir(e: Engine) -> str | None:
    if e.id in SAMPLE_DIR_OVERRIDE:
        return SAMPLE_DIR_OVERRIDE[e.id]
    if e.start and "/" in e.start:
        d = e.start.rsplit("/", 1)[0]
        return None if d == "hub" else d
    return None


async def _worker_health(port: int) -> dict | None:
    try:
        r = await services.client().get(f"http://127.0.0.1:{port}/health", timeout=1.5)
        return (r.json() if r.status_code == 200 else None) if r.status_code == 200 else None
    except (httpx.HTTPError, ValueError):
        return None


_llm_probe: tuple[float, str, bool] | None = None


async def _llm_online(full: dict) -> bool:
    """openai: GET {base_url}/models (kèm key), cache 30 s — server từ xa không bị gọi mỗi nhịp 2 s.
    anthropic: không gọi API, chỉ xem đã có key (Cài đặt hoặc ANTHROPIC_API_KEY)."""
    global _llm_probe
    if full["provider"] == "anthropic":
        a = full["anthropic"]
        if a.get("auth") == "access_token":
            return bool(a.get("auth_token") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
        return bool(a.get("api_key") or os.environ.get("ANTHROPIC_API_KEY"))
    o = full["openai"]
    sig = f"{o.get('base_url')}|{bool(o.get('api_key'))}"
    if _llm_probe and _llm_probe[1] == sig and time.monotonic() - _llm_probe[0] < 30:
        return _llm_probe[2]
    ok = False
    try:
        r = await services.client().get(o["base_url"].rstrip("/") + "/models", timeout=1.5,
                                        headers={"Authorization": f"Bearer {o['api_key']}"} if o.get("api_key") else None)
        ok = r.status_code == 200
    except httpx.HTTPError:
        pass
    _llm_probe = (time.monotonic(), sig, ok)
    return ok


async def snapshot() -> dict:
    reg = load_registry()
    engines = reg.engines
    online = await asyncio.gather(*[reg.ahealth(e) for e in engines])
    on = {e.id: o for e, o in zip(engines, online)}
    wh = {k: await _worker_health(w["port"]) for k, w in reg.workers.items()}

    ctr: dict[str, dict] = {}
    ctr_error = None
    if containers.enabled():
        try:
            ctr = await containers.list_services()
        except (httpx.HTTPError, GatewayError) as ex:
            ctr_error = f"không đọc được trạng thái container: {getattr(ex, 'message', None) or type(ex).__name__}"

    def cinfo(e: Engine) -> dict | None:
        return ctr.get(e.container) if e.container else None

    tts = []
    for e in reg.of_kind("tts"):
        key = f"tts-{e.id}"
        sd = _samples_dir(e)
        c = cinfo(e)
        tts.append({**e.manifest(), "port": _port_of(e.url), "online": on[e.id],
                    # chế độ container: "managed" = container đang chạy (UI hiện "đang khởi động" khi chưa healthy)
                    "managed": c["state"] == "running" if c else sup.managed(key),
                    "since": c["since"] if c else sup.since(key),
                    "startable": bool(c and c["exists"]) if c else _script_ok(e.start),
                    "container": c, "sampleDir": sd, "sampleFiles": list_wavs(sd) if sd else []})
    stt = []
    for e in reg.of_kind("stt"):
        h = wh.get(e.worker or "")
        stt.append({**e.manifest(), "port": _port_of(e.url), "online": on[e.id],
                    "loaded": bool(h and e.engine in (h.get("loaded") or []))})
    workers = {}
    for k, w in reg.workers.items():
        h = wh.get(k)
        workers[k] = {"port": w["port"], "engines": w.get("engines", ""), "online": bool(h),
                      "loaded": (h or {}).get("loaded", []), "managed": sup.managed(f"stt-{k}"),
                      "since": sup.since(f"stt-{k}"), "installed": (ROOT / w["python"]).exists(),
                      "pre": w.get("pre")}
    for e in reg.of_kind("stt"):                     # chế độ container: mỗi container STT là một "worker"
        c = cinfo(e)
        if not c or (e.worker or e.container) in workers:
            continue
        k = e.worker or e.container
        group = [x for x in reg.of_kind("stt") if (x.worker or x.container) == k]
        workers[k] = {"port": _port_of(e.url), "engines": ",".join(x.engine or x.id for x in group),
                      "online": any(on[x.id] for x in group), "loaded": [], "managed": c["state"] == "running",
                      "since": c["since"], "installed": c["exists"], "container": c}
    full = settings.llm_config()
    prov = full["provider"]
    cur = full[prov]
    base_url = cur.get("base_url") or ("https://api.anthropic.com" if prov == "anthropic" else "")
    llm = {"provider": prov, "model": cur.get("model"), "base_url": base_url, "online": await _llm_online(full),
           "startable": prov == "openai" and bool(full.get("start")), "port": _port_of(base_url) if prov == "openai" else None,
           "start": full.get("start") if prov == "openai" else None}
    return {"tts": tts, "stt": stt, "workers": workers, "llm": llm,
            "containers": {"enabled": containers.enabled(), "error": ctr_error, "services": ctr},
            "admin_token": bool(os.environ.get("VV_ADMIN_TOKEN"))}


@router.get("/health")
async def health():
    reg = load_registry()
    online = await asyncio.gather(*[reg.ahealth(e) for e in reg.engines])
    return {"status": "ok", "uptime_s": round(time.time() - START_TIME),
            "engines": {e.id: o for e, o in zip(reg.engines, online)}, "queues": services.queue_depths()}


@router.get("/v1/engines")
async def engines():
    return await snapshot()


async def _control(kind_id: str, action: str) -> dict:
    """kind_id: id engine TTS | khoá worker STT | id engine STT (→ worker của nó) | tên service container | 'llm'."""
    reg = load_registry()
    if containers.enabled() and kind_id != "llm":
        svc = await containers.service_for(kind_id)
        if svc:
            res = await containers.control(svc, action)
            for e in reg.engines:
                if e.container == svc and action == "stop":
                    reg.mark_down(e)
            return res
    if kind_id == "llm":
        cfg = reg.llm or {}
        if action == "start":
            if not cfg.get("start"):
                raise GatewayError("llm chưa có lệnh khởi động", 400, "not_startable")
            await _run_sh(cfg["start"])
            return {"started": "llm"}
        stop = cfg.get("stop") or (cfg["start"].replace("docker start", "docker stop") if cfg.get("start", "").startswith("docker start") else None)
        if not stop:
            raise GatewayError("llm chưa có lệnh dừng", 400, "not_stoppable")
        await _run_sh(stop)
        return {"stopped": "llm"}

    if kind_id in reg.workers or (kind_id in reg.by_id and reg.by_id[kind_id].kind == "stt"):
        wk = kind_id if kind_id in reg.workers else (reg.by_id[kind_id].worker or "")
        w = reg.workers.get(wk)
        if not w:
            raise GatewayError(f"engine '{kind_id}' không thuộc worker nào", 400, "not_startable")
        key = f"stt-{wk}"
        if action == "stop":
            return sup.stop(key, w["port"])
        if not (ROOT / w["python"]).exists():
            raise GatewayError(f"chưa cài venv cho worker '{wk}' ({w['python']})", 400, "not_startable")
        if w.get("pre"):
            await _run_sh(w["pre"])
        script = STT_SERVER if STT_SERVER.exists() else ROOT / "hub" / "stt_serve.py"
        return sup.start(key, [str(ROOT / w["python"]), str(script), "--port", str(w["port"]), "--engines", w["engines"]])

    e = reg.get(kind_id)
    key = f"tts-{e.id}"
    if action == "stop":
        if e.stop:
            await _run_sh(e.stop)
        reg.mark_down(e)
        return sup.stop(key, _port_of(e.url))
    if not _script_ok(e.start):
        raise GatewayError(f"engine '{e.id}' chưa có script khởi động", 400, "not_startable")
    return sup.start(key, e.start, shell=True)


def require_admin(request: Request) -> None:
    """VV_ADMIN_TOKEN đặt → bật/tắt engine cần header `Authorization: Bearer <token>` (hoặc `X-Admin-Token`).
    Gateway public qua Cloudflare: không đặt token thì ai mở được trang cũng tắt được engine."""
    want = os.environ.get("VV_ADMIN_TOKEN", "")
    if not want:
        return
    got = request.headers.get("x-admin-token") or request.headers.get("authorization", "").removeprefix("Bearer ").strip()
    if not hmac.compare_digest(got.encode(), want.encode()):
        raise GatewayError("cần mã quản trị (VV_ADMIN_TOKEN) để bật/tắt engine", 401, "admin_token_required")


@router.post("/v1/engines/{engine_id}/{action}")
async def engine_action(engine_id: str, action: str, request: Request):
    if action not in ("start", "stop"):
        raise GatewayError("action phải là start | stop", 400)
    require_admin(request)
    if engine_id == "all" and containers.enabled():
        svcs = await containers.list_services(max_age=0)
        done = []
        for name, c in svcs.items():
            if c["exists"] and (c["engine"] if action == "start" else True) and \
                    (c["state"] != "running") == (action == "start"):
                r = await containers.control(name, action)
                done += r.get("started" if action == "start" else "stopped", [])
        asyncio.create_task(_push_status())
        return {("started" if action == "start" else "stopped"): sorted(set(done))}
    if engine_id == "all":
        reg = load_registry()
        done = []
        if action == "start":
            for e in reg.of_kind("tts"):
                if _script_ok(e.start) and not sup.managed(f"tts-{e.id}") and not await reg.ahealth(e):
                    sup.start(f"tts-{e.id}", e.start, shell=True)
                    done.append(e.id)
            for k, w in reg.workers.items():
                if (ROOT / w["python"]).exists() and not sup.managed(f"stt-{k}"):
                    with contextlib.suppress(GatewayError):
                        await _control(k, "start")
                        done.append(k)
            return {"started": done}
        for e in reg.of_kind("tts"):
            if sup.managed(f"tts-{e.id}") or await reg.ahealth(e):
                if "stopped" in await _control(e.id, "stop"):
                    done.append(e.id)
        for k in reg.workers:
            if "stopped" in sup.stop(f"stt-{k}", reg.workers[k]["port"]):
                done.append(k)
        return {"stopped": done}
    res = await _control(engine_id, action)
    asyncio.create_task(_push_status())
    return res


# ---------------------------------------------------------------- SSE
@router.get("/events")
async def events(request: Request):
    q = bus.subscribe()
    if "status" not in bus.last:
        await _push_status()

    async def gen():
        try:
            yield "retry: 2000\n\n"
            for m in bus.snapshot_messages():
                yield m
            while True:
                try:
                    yield await asyncio.wait_for(q.get(), 15)
                except asyncio.TimeoutError:
                    yield ": ka\n\n"
        finally:
            bus.unsubscribe(q)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.get("/api/testset")
async def testset():
    f = TESTSET_DIR / "refs.tsv"
    if not f.exists():
        return []
    rows = []
    for line in f.read_text(encoding="utf-8").strip().splitlines():
        name, _, ref = line.partition("\t")
        if name:
            rows.append({"file": f"stt-testset/{name}", "ref": ref})
    return rows


@router.get("/files/{path:path}")
async def files(path: str):
    p = (ROOT / path).resolve()
    if ROOT.resolve() not in p.parents or p.suffix.lower() != ".wav" or not p.is_file():
        raise GatewayError("không tìm thấy file", 404, "not_found")
    return FileResponse(p, media_type="audio/wav")


# ---------------------------------------------------------------- vòng lặp nền
_last_status_json = ""


async def _push_status() -> None:
    global _last_status_json
    s = await snapshot()
    j = json.dumps(s, sort_keys=True, default=str)
    if j != _last_status_json:
        _last_status_json = j
        bus.emit("status", s)


_docker_state: dict = {}


async def _docker() -> None:
    global _docker_state
    if containers.enabled():
        try:
            _docker_state = {k: v["status"] for k, v in (await containers.list_services()).items()}
        except (httpx.HTTPError, GatewayError) as e:
            _docker_state = {"error": f"docker-proxy không phản hồi ({type(e).__name__})"}
        return
    try:
        def run():
            return subprocess.run(["docker", "ps", "-a", "--filter", "name=wyoming", "--filter", "name=ollama",
                                   "--format", "{{.Names}}|{{.Status}}"], capture_output=True, text=True, timeout=5)
        r = await asyncio.to_thread(run)
        _docker_state = dict(l.split("|", 1) for l in r.stdout.strip().splitlines() if "|" in l)
    except (OSError, subprocess.SubprocessError):
        _docker_state = {"error": "docker không phản hồi"}


def _port_mem(ports: set[int]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    try:
        for c in psutil.net_connections(kind="tcp"):
            if c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.port in ports and c.pid:
                try:
                    mem = psutil.Process(c.pid).memory_info().rss
                except psutil.Error:
                    mem = None
                out[str(c.laddr.port)] = {"pid": c.pid, "mem": mem}
    except (psutil.Error, OSError):
        pass
    return out


async def _tick_loop() -> None:
    n = 0
    psutil.cpu_percent(None)
    while True:
        await asyncio.sleep(TICK)
        try:
            if n % 3 == 0 and bus.clients:
                await _docker()
            n += 1
            if not bus.clients:
                continue
            await _push_status()
            reg = load_registry()
            ports = {_port_of(e.url) for e in reg.engines} | {w["port"] for w in reg.workers.values()}
            ports = {p for p in ports if p}
            vm = psutil.virtual_memory()
            bus.emit("metrics", {
                "t": int(time.time() * 1000), "cpu": psutil.cpu_percent(None) / 100.0,
                "memUsed": vm.total - vm.available, "memTotal": vm.total,
                "ports": await asyncio.to_thread(_port_mem, ports), "docker": _docker_state,
                "queues": services.queue_depths()})
        except asyncio.CancelledError:
            raise
        except Exception:      # noqa: BLE001 - vòng giám sát không được chết
            log.exception("tick lỗi")


async def _log_loop() -> None:
    pos: dict[str, int] = {}
    while True:
        await asyncio.sleep(1.0)
        try:
            if not LOGS_DIR.exists():
                continue
            for p in LOGS_DIR.glob("*.log"):
                size = p.stat().st_size
                cur = pos.get(p.name, max(0, size - 4000))
                if size < cur:
                    pos[p.name] = 0
                    continue
                if size == cur:
                    pos[p.name] = cur
                    continue
                with open(p, "rb") as f:
                    f.seek(cur)
                    buf = f.read(min(size - cur, 64000))
                pos[p.name] = cur + len(buf)
                lines = [l for l in buf.decode("utf-8", "replace").replace("\r", "\n").split("\n") if l.strip()][-50:]
                if lines and bus.clients:
                    bus.emit("log", {"src": p.stem, "lines": lines}, keep=False)
        except asyncio.CancelledError:
            raise
        except Exception:      # noqa: BLE001
            log.exception("log tail lỗi")


@contextlib.asynccontextmanager
async def lifespan(app):
    from .api_history import purge_loop
    tasks = [asyncio.create_task(_tick_loop()), asyncio.create_task(_log_loop()), asyncio.create_task(purge_loop())]
    try:
        yield
    finally:
        for t in tasks:
            t.cancel()
        for t in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t
        if os.environ.get("VV_KEEP_WORKERS") != "1":
            sup.stop_all()           # chỉ tiến trình do gateway bật
