"""MCP server (stdio) cho gateway viet-voice: speak / transcribe / list_voices / list_engines / clone_voice."""
import os
import subprocess
import time
import uuid
from pathlib import Path

import httpx
from mcp.server.fastmcp import FastMCP

GATEWAY = os.environ.get("VV_GATEWAY", "http://127.0.0.1:8700").rstrip("/")
CACHE_DIR = Path(os.environ.get("VV_MCP_CACHE", "/home/tuan/workspace/viet-voice/.cache/mcp"))
TIMEOUT = float(os.environ.get("VV_TIMEOUT", "120"))
START_HINT = "cd gateway && uv run uvicorn app.main:app --port 8700"

mcp = FastMCP("viet-voice")


class GatewayError(RuntimeError):
    pass


async def _request(method: str, path: str, **kw) -> httpx.Response:
    try:
        async with httpx.AsyncClient(base_url=GATEWAY, timeout=TIMEOUT) as c:
            r = await c.request(method, path, **kw)
    except (httpx.ConnectError, httpx.ConnectTimeout):
        raise GatewayError(
            f"Gateway không chạy tại {GATEWAY}. Bật bằng: `{START_HINT}` "
            "(hoặc đặt VV_GATEWAY tới địa chỉ khác)."
        )
    except httpx.HTTPError as e:
        raise GatewayError(f"Lỗi kết nối gateway {GATEWAY}: {e!r}")
    if r.status_code >= 400:
        try:
            msg = r.json()["error"]["message"]
        except Exception:
            msg = r.text[:300]
        raise GatewayError(f"Gateway trả {r.status_code} cho {path}: {msg}")
    return r


def _play(path: Path) -> None:
    """Phát nền trên Windows, không chặn tool."""
    if os.name != "nt":
        raise GatewayError("play chỉ hỗ trợ Windows")
    cmd = f"(New-Object System.Media.SoundPlayer '{path}').PlaySync()"
    subprocess.Popen(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=0x08000000 | 0x00000008,  # CREATE_NO_WINDOW | DETACHED_PROCESS
    )


@mcp.tool()
async def speak(text: str, voice: str | None = None, model: str = "tts-fast", play: bool = True) -> str:
    """Đọc `text` bằng TTS tiếng Việt, lưu wav và (mặc định) phát ngay trên loa. Trả đường dẫn wav + thời gian."""
    body = {"model": model, "input": text, "response_format": "wav"}
    if voice:
        body["voice"] = voice
    t0 = time.perf_counter()
    try:
        r = await _request("POST", "/v1/audio/speech", json=body)
    except GatewayError as e:
        return f"LỖI: {e}"
    dt = time.perf_counter() - t0
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = CACHE_DIR / f"speak-{int(time.time())}-{uuid.uuid4().hex[:6]}.wav"
    out.write_bytes(r.content)
    info = f"{out.as_posix()} ({len(r.content)} byte, tổng hợp {dt:.2f}s"
    if not play:
        return info + ", không phát)"
    try:
        _play(out)
    except Exception as e:  # noqa: BLE001
        return info + f", KHÔNG phát được: {e})"
    return info + ", đang phát)"


@mcp.tool()
async def transcribe(path: str, model: str = "stt-fast") -> str:
    """Chuyển file audio (đường dẫn trên máy này) thành văn bản tiếng Việt."""
    p = Path(path)
    if not p.is_file():
        return f"LỖI: không thấy file {path}"
    t0 = time.perf_counter()
    try:
        r = await _request(
            "POST", "/v1/audio/transcriptions",
            data={"model": model, "response_format": "json"},
            files={"file": (p.name, p.read_bytes(), "audio/wav")},
        )
    except GatewayError as e:
        return f"LỖI: {e}"
    text = r.json().get("text", "")
    return f"{text}\n(model {model}, {time.perf_counter() - t0:.2f}s)"


@mcp.tool()
async def list_voices(model: str | None = None) -> str:
    """Liệt kê giọng đọc, tuỳ chọn lọc theo engine/model."""
    try:
        r = await _request("GET", "/v1/voices", params={"model": model} if model else None)
    except GatewayError as e:
        return f"LỖI: {e}"
    data = r.json()
    voices = data.get("data", data) if isinstance(data, dict) else data
    if not voices:
        return "Không có giọng nào."
    lines = []
    for v in voices:
        if isinstance(v, dict):
            lines.append(f"- {v.get('id') or v.get('name')} (engine: {v.get('engine', '?')}, tên: {v.get('name', '')})")
        else:
            lines.append(f"- {v}")
    return "\n".join(lines)


def _engine_line(m: dict) -> str:
    md = m.get("metadata") or {}
    bits = [str(md[k]) for k in ("kind", "name") if md.get(k)]
    if md.get("online") is not None:
        bits.append("online" if md["online"] else "offline")
    if md.get("rtf_cpu") is not None:
        bits.append(f"rtf_cpu={md['rtf_cpu']}")
    return f"- {m.get('id')}" + (" — " + ", ".join(bits) if bits else "")

@mcp.tool()
async def list_engines() -> str:
    """Liệt kê engine/model TTS và STT của gateway (GET /v1/models)."""
    try:
        r = await _request("GET", "/v1/models")
    except GatewayError as e:
        return f"LỖI: {e}"
    data = r.json()
    items = data.get("data", data) if isinstance(data, dict) else data
    return "\n".join(
        _engine_line(m) for m in items
    ) or "Không có model."


@mcp.tool()
async def clone_voice(name: str, path: str, consent: bool, model: str = "vieneu") -> str:
    """Clone giọng từ file wav mẫu. Chỉ chạy khi `consent=True` (chủ giọng đã đồng ý rõ ràng)."""
    if consent is not True:
        return "TỪ CHỐI: cần consent=True — chỉ clone giọng khi chủ giọng đã đồng ý."
    p = Path(path)
    if not p.is_file():
        return f"LỖI: không thấy file {path}"
    try:
        r = await _request(
            "POST", "/v1/voices",
            data={"name": name, "model": model, "consent": "true"},
            files={"file": (p.name, p.read_bytes(), "audio/wav")},
        )
    except GatewayError as e:
        return f"LỖI: {e}"
    v = r.json()
    return f"Đã tạo giọng: id={v.get('id')} (engine {v.get('engine', model)})"


if __name__ == "__main__":
    mcp.run(transport="stdio")
