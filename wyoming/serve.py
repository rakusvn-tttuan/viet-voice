"""OpenAI-compatible TTS (POST /v1/audio/speech, GET /health) -> proxy sang container Wyoming.

Chạy: python serve.py [--port 8604] [--wyoming-port 10300]   (bind 127.0.0.1)
"""
import argparse, asyncio, io, json, re, unicodedata, wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from wyoming_client import get_info, synthesize

ARGS = None
VOICES = []  # tên giọng Wyoming


def slug(s):
    s = unicodedata.normalize("NFD", s).replace("đ", "d").replace("Đ", "D")
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").lower()
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


def pick_voice(v):
    if not v or v in ("default", "alloy"):
        return VOICES[0]
    for n in VOICES:
        if v == n or slug(v) == slug(n) or slug(n).startswith(slug(v)):
            return n
    return None


def wav_bytes(pcm, fmt):
    rate, width, ch = fmt
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(pcm)
    return b.getvalue()


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json", extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _err(self, code, msg):
        self._send(code, json.dumps({"error": {"message": msg}}, ensure_ascii=False).encode())

    def do_GET(self):
        if self.path == "/health":
            self._send(200, b'{"status":"ok"}')
        elif self.path == "/v1/voices":
            self._send(200, json.dumps(VOICES, ensure_ascii=False).encode())
        else:
            self._err(404, "not found")

    def do_POST(self):
        if self.path != "/v1/audio/speech":
            return self._err(404, "not found")
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        except Exception:
            return self._err(400, "invalid JSON")
        text = (req.get("input") or "").strip()
        if not text:
            return self._err(400, "'input' is required")
        if req.get("response_format", "wav") != "wav":
            return self._err(400, "only response_format=wav is supported")
        voice = pick_voice(req.get("voice"))
        if voice is None:
            return self._err(400, f"unknown voice; available: {VOICES}")
        try:
            pcm, fmt, tt, _ = asyncio.run(synthesize("127.0.0.1", ARGS.wyoming_port, text, voice))
        except Exception as e:
            return self._err(502, f"wyoming backend error: {e}")
        dur = len(pcm) / (fmt[0] * fmt[1] * fmt[2])
        self._send(200, wav_bytes(pcm, fmt), "audio/wav",
                   {"X-RTF": f"{tt / dur:.3f}" if dur else "0", "X-Voice": slug(voice)})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8604)
    ap.add_argument("--wyoming-port", type=int, default=10300)
    ARGS = ap.parse_args()
    info = asyncio.run(get_info("127.0.0.1", ARGS.wyoming_port))
    VOICES = [v.name for p in info.tts for v in p.voices]
    print(f"voices={VOICES}; listening on 127.0.0.1:{ARGS.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", ARGS.port), H).serve_forever()
