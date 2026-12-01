"""Chạy nguyên script worker có sẵn trong container mà không sửa nó.

  python entry.py <script.py> [args...]

Việc làm trước khi chạy script:
  * bind 0.0.0.0 (hoặc $BIND_HOST) thay cho 127.0.0.1 cứng trong script (http.server và uvicorn);
  * $WYOMING_MAP = "127.0.0.1:10300=wyoming-zip:10300;127.0.0.1:10301=wyoming-gip:10300"
    đổi đích kết nối Wyoming (script gọi 127.0.0.1:<cổng host>, trong compose là tên service).
"""
import os, runpy, sys

BIND = os.environ.get("BIND_HOST", "0.0.0.0")

import http.server

_Orig = http.server.ThreadingHTTPServer


class _Server(_Orig):
    def __init__(self, addr, *a, **k):
        super().__init__((BIND, addr[1]), *a, **k)


http.server.ThreadingHTTPServer = _Server

try:
    import uvicorn

    _run = uvicorn.run

    def _bind_run(app, *a, **k):
        k["host"] = BIND
        return _run(app, *a, **k)

    uvicorn.run = _bind_run
except ImportError:
    pass

script = os.path.abspath(sys.argv[1])
sys.path.insert(0, os.path.dirname(script))

wmap = {}
for item in filter(None, os.environ.get("WYOMING_MAP", "").split(";")):
    src, _, dst = item.partition("=")
    host, _, port = dst.rpartition(":")
    wmap[src.strip()] = (host, int(port))

if wmap:
    wy = os.environ.get("WYOMING_DIR") or os.path.dirname(script)
    sys.path.insert(0, wy)
    import wyoming_client as wc

    def _redirect(fn):
        def inner(host, port, *a, **k):
            host, port = wmap.get(f"{host}:{port}", (host, port))
            return fn(host, port, *a, **k)
        return inner

    for name in ("get_info", "synthesize", "transcribe"):
        if hasattr(wc, name):
            setattr(wc, name, _redirect(getattr(wc, name)))

sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
