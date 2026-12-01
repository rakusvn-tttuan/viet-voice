"""Resident STT server for the demo hub: keeps models loaded between requests.

  <venv python> stt_serve.py --port 8611 --engines gipformer,gipformer-int8,vietasr
  <venv python> stt_serve.py --port 8613 --engines wyoming-zipformer=10300,wyoming-gipformer=10301

POST /transcribe?engine=<name>  body = WAV bytes  ->  {"text", "ms", "audio_s", "load_ms"}
GET  /health                                    ->  {"engines": [...], "loaded": [...]}
Local engines come from ../stt/engines.py (run with venv-onnx or venv-torch);
wyoming-* engines go to a Wyoming container through ../wyoming/wyoming_client.py (run with wyoming/.venv).
Audio is peak-normalised to 0.7 first (the FLEURS clips are very quiet; Wyoming models return nothing otherwise).
"""
import argparse, array, asyncio, json, os, struct, sys, tempfile, threading, time, wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.stdout.reconfigure(encoding="utf-8")

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--engines", required=True, help="comma list; wyoming-x=PORT for Wyoming containers")
A = ap.parse_args()

ENGINES = {}  # name -> wyoming port or None
for e in A.engines.split(","):
    n, _, p = e.strip().partition("=")
    ENGINES[n] = int(p) if p else None

LOADED, LOCK = {}, threading.Lock()


def read_wav(path):
    """Minimal RIFF reader: PCM16 or float32 -> (mono float list, rate)."""
    b = open(path, "rb").read()
    if b[:4] != b"RIFF" or b[8:12] != b"WAVE":
        raise ValueError("không phải file WAV")
    off, fmt, data = 12, None, None
    while off + 8 <= len(b):
        cid, size = b[off:off + 4], struct.unpack("<I", b[off + 4:off + 8])[0]
        if cid == b"fmt ":
            fmt = struct.unpack("<HHIIHH", b[off + 8:off + 24])
        elif cid == b"data":
            data = b[off + 8:off + 8 + size]
        off += 8 + size + (size & 1)
    tag, ch, rate, _, _, bits = fmt
    if tag == 0xFFFE:  # WAVE_FORMAT_EXTENSIBLE: real tag in the sub-format GUID
        tag = 3 if bits == 32 else 1
    if tag == 1 and bits == 16:
        a = array.array("h", data[: len(data) // 2 * 2]); x = [v / 32768 for v in a]
    elif tag == 3 and bits == 32:
        a = array.array("f", data[: len(data) // 4 * 4]); x = list(a)
    else:
        raise ValueError(f"WAV không hỗ trợ (format {tag}, {bits} bit)")
    if ch > 1:
        x = [sum(x[i:i + ch]) / ch for i in range(0, len(x) - ch + 1, ch)]
    return x, rate


def normalize(src, dst, peak=0.7):
    x, rate = read_wav(src)
    m = max((abs(v) for v in x), default=0) or 1
    g = peak / m
    a = array.array("h", (max(-32768, min(32767, int(v * g * 32767))) for v in x))
    with wave.open(dst, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(a.tobytes())
    return len(x) / rate


def get_fn(name):
    with LOCK:
        if name in LOADED:
            return LOADED[name], 0
        t0 = time.perf_counter()
        port = ENGINES[name]
        if port is not None:
            sys.path.insert(0, os.path.join(ROOT, "wyoming"))
            from wyoming_client import transcribe
            fn = lambda p: asyncio.run(transcribe("127.0.0.1", port, p))[0]
        else:
            sys.path.insert(0, os.path.join(ROOT, "stt"))
            from engines import load
            fn = load(name)
        LOADED[name] = fn
        return fn, (time.perf_counter() - t0) * 1000


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/health":
            return self._json(200, {"engines": list(ENGINES), "loaded": list(LOADED)})
        self._json(404, {"error": "not found"})

    def do_POST(self):
        u = urlparse(self.path)
        eng = (parse_qs(u.query).get("engine") or [""])[0]
        if u.path != "/transcribe" or eng not in ENGINES:
            return self._json(400, {"error": f"engine phải là một trong {list(ENGINES)}"})
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        with tempfile.TemporaryDirectory() as d:
            src, dst = os.path.join(d, "in.wav"), os.path.join(d, "norm.wav")
            open(src, "wb").write(body)
            try:
                dur = normalize(src, dst)
                fn, load_ms = get_fn(eng)
                t0 = time.perf_counter()
                text = fn(dst)
                ms = (time.perf_counter() - t0) * 1000
            except Exception as ex:  # report to the page instead of dropping the connection
                return self._json(500, {"error": f"{type(ex).__name__}: {ex}"})
        self._json(200, {"text": text, "ms": round(ms), "audio_s": round(dur, 2), "load_ms": round(load_ms)})


print(f"stt_serve on 127.0.0.1:{A.port} engines={list(ENGINES)}", flush=True)
ThreadingHTTPServer(("127.0.0.1", A.port), H).serve_forever()
