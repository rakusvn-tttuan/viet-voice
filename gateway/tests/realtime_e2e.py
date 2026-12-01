#!/usr/bin/env python
"""End-to-end check of WS /v1/realtime against a running gateway (stand-alone, not a pytest file).

    cd gateway && uv run python tests/realtime_e2e.py                       # all scenarios
    uv run python tests/realtime_e2e.py --scenario agent --file 3 --tts nghitts --stt gipformer
    uv run python tests/realtime_e2e.py --url ws://127.0.0.1:8700/v1/realtime --json out.json

Scenarios: transcription | agent | switch (transcription -> agent -> transcription in ONE session) | bargein.
Audio is sent in real time (40 ms frames) from stt-testset/*.wav followed by trailing silence, so the numbers
include the VAD end-of-speech wait. Needs: websockets, numpy. LLM for agent mode: docker start ollama-bench.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import re
import struct
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import websockets

ROOT = Path(__file__).resolve().parents[2]
TESTSET = ROOT / "stt-testset"
SR = 16000
FRAME_MS = 40
TAIL = 1.6          # trailing silence after each utterance (set from --silence-ms in main)


# ---------------------------------------------------------------- audio / text helpers
def load_wav(path: Path) -> np.ndarray:
    """PCM16 / float32 / extensible WAV -> float32 mono 16 kHz (no resampling: the testset is 16 kHz)."""
    b = path.read_bytes()
    assert b[:4] == b"RIFF" and b[8:12] == b"WAVE", "not a WAV"
    pos, fmt, data = 12, None, None
    while pos + 8 <= len(b):
        cid, size = b[pos:pos + 4], struct.unpack("<I", b[pos + 4:pos + 8])[0]
        body = b[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            tag, ch, sr, _, _, bits = struct.unpack("<HHIIHH", body[:16])
            if tag == 0xFFFE:
                tag = struct.unpack("<H", body[24:26])[0]
            fmt = (tag, ch, sr, bits)
        elif cid == b"data":
            data = body
        pos += 8 + size + (size & 1)
    tag, ch, sr, bits = fmt
    x = (np.frombuffer(data, "<i2").astype(np.float32) / 32768 if tag == 1 and bits == 16
         else np.frombuffer(data, "<f4").astype(np.float32) if tag == 3 else None)
    assert x is not None, f"unsupported WAV format {fmt}"
    x = x.reshape(-1, ch).mean(axis=1)
    assert sr == SR, f"{path.name}: {sr} Hz, expected 16000"
    return x


def pcm16_b64(x: np.ndarray) -> str:
    return base64.b64encode((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()).decode()


def norm(s: str) -> list[str]:
    s = unicodedata.normalize("NFC", s.lower())
    return re.sub(r"[^\w\s]", " ", s).split()


def wer(ref: str, hyp: str) -> float:
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)] / max(1, len(r))


def testset(idx: int) -> tuple[Path, str]:
    rows = [l.split("\t", 1) for l in (TESTSET / "refs.tsv").read_text(encoding="utf-8").splitlines() if l.strip()]
    f, ref = rows[idx % len(rows)]
    return TESTSET / f, ref


# ---------------------------------------------------------------- client
class Client:
    def __init__(self, ws):
        self.ws = ws
        self.t0 = time.perf_counter()
        self.events: list[tuple[float, dict]] = []
        self.verbose = True
        self._reader = asyncio.create_task(self._read())

    def now(self) -> float:
        return (time.perf_counter() - self.t0) * 1000

    async def _read(self):
        try:
            async for raw in self.ws:
                ev = json.loads(raw)
                self.events.append((self.now(), ev))
                if self.verbose:
                    self._print(self.now(), ev)
        except websockets.ConnectionClosed:
            pass

    @staticmethod
    def _print(t, ev):
        e = dict(ev)
        typ = e.pop("type")
        if "audio" in e:
            e["audio"] = f"<{len(e['audio']) * 3 // 4} bytes>"
        if typ == "session.created" or typ == "session.updated":
            s = e.get("session", {})
            e = {k: s.get(k) for k in ("mode", "stt_model", "tts_model", "voice", "tts_sample_rate", "vad_backend")}
        print(f"  {t:8.0f} ms  < {typ:55s} {json.dumps(e, ensure_ascii=False)[:150]}")

    async def send(self, type_: str, **kw):
        await self.ws.send(json.dumps({"type": type_, **kw}))

    async def speak(self, x: np.ndarray, tail_s: float = 1.5, pace: bool = True) -> float:
        """Send x then silence at real-time pace. Returns client time (ms) when the speech part ended."""
        step = SR * FRAME_MS // 1000
        n_speech = len(x)
        x = np.concatenate([np.zeros(step * 5, np.float32), x, np.zeros(int(SR * tail_s), np.float32)])
        t_start = time.perf_counter()
        t_end_speech = None
        for k, i in enumerate(range(0, len(x), step)):
            await self.send("input_audio_buffer.append", audio=pcm16_b64(x[i:i + step]))
            if t_end_speech is None and i + step >= step * 5 + n_speech:
                t_end_speech = self.now()
            if pace:
                await asyncio.sleep(max(0.0, t_start + (k + 1) * FRAME_MS / 1000 - time.perf_counter()))
        return t_end_speech or self.now()

    async def wait(self, type_: str, since: float = 0, timeout: float = 30, **match):
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            for t, ev in self.events:
                if t >= since and ev["type"] == type_ and all(ev.get(k) == v for k, v in match.items()):
                    return t, ev
            await asyncio.sleep(0.02)
        raise TimeoutError(f"timeout waiting for {type_} {match}")

    def of(self, type_: str, since: float = 0):
        return [(t, e) for t, e in self.events if t >= since and e["type"] == type_]

    async def close(self):
        await self.ws.close()
        await self._reader


async def connect(args) -> Client:
    ws = await websockets.connect(args.url, max_size=None)
    c = Client(ws)
    await c.wait("session.created", timeout=10)
    return c


def session_cfg(args, mode: str) -> dict:
    cfg = {"mode": mode, "stt_model": args.stt, "tts_model": args.tts, "voice": args.voice, "llm_model": args.llm}
    cfg = {k: v for k, v in cfg.items() if v is not None}
    cfg["vad"] = {"silence_ms": args.silence_ms}      # FLEURS sentences pause > 600 ms inside; keep them in one utterance
    return cfg


def tail(args) -> float:
    return args.silence_ms / 1000 + 0.6


# ---------------------------------------------------------------- scenarios
async def transcribe_once(c: Client, x: np.ndarray, ref: str, label: str) -> dict:
    t_in = c.now()
    t_end = await c.speak(x, tail_s=TAIL)
    t_done, done = await c.wait("conversation.item.input_audio_transcription.completed", since=t_in)
    started = c.of("input_audio_buffer.speech_started", t_in)[0][0]
    stopped = c.of("input_audio_buffer.speech_stopped", t_in)[0][0]
    partials = [t for t, _ in c.of("conversation.item.input_audio_transcription.delta", t_in)]
    return {
        "scenario": label, "ref": ref, "hyp": done["transcript"], "wer": round(wer(ref, done["transcript"]), 3),
        "audio_s": done.get("audio_s"), "partials": len(partials),
        "first_partial_ms": round(partials[0] - started) if partials else None,
        "speech_stopped_after_end_ms": round(stopped - t_end), "stt_ms": done["stt_ms"],
        "final_after_clip_end_ms": round(t_done - t_end), "final_after_vad_stop_ms": round(t_done - stopped),
    }


async def agent_once(c: Client, x: np.ndarray, label: str) -> dict:
    t_in = c.now()
    t_end = await c.speak(x, tail_s=TAIL)
    _, done = await c.wait("response.done", since=t_in, timeout=90)
    comp = c.of("conversation.item.input_audio_transcription.completed", t_in)
    first_audio = c.of("response.audio.delta", t_in)
    first_text = c.of("response.text.delta", t_in)
    u = done.get("usage", {})
    return {
        "scenario": label, "transcript": comp[0][1]["transcript"] if comp else None,
        "reply": done["response"].get("transcript"), "status": done["response"]["status"],
        "stt_ms": comp[0][1]["stt_ms"] if comp else None, "llm_ms": u.get("llm_ms"), "llm_first_ms": u.get("llm_first_ms"),
        "ttfb_ms": u.get("ttfb_ms"), "tts_ms": u.get("tts_ms"), "endpoint_ms": u.get("endpoint_ms"),
        "first_text_after_speech_end_ms": round(first_text[0][0] - t_end) if first_text else None,
        "first_audio_after_speech_end_ms": round(first_audio[0][0] - t_end) if first_audio else None,
        "audio_chunks": len(first_audio),
    }


async def scenario_transcription(args) -> list[dict]:
    print("\n=== transcription ===")
    c = await connect(args)
    await c.send("session.update", session=session_cfg(args, "transcription"))
    await c.wait("session.updated")
    out = []
    if args.warmup:
        print("-- warm-up (not counted: engines load their model on first use)")
        wf, wref = testset(7)
        await transcribe_once(c, load_wav(wf), wref, "warmup")
    for i in args.files:
        f, ref = testset(i)
        print(f"-- file {f.name}")
        out.append(await transcribe_once(c, load_wav(f), ref, "transcription"))
    await c.close()
    return out


async def scenario_agent(args) -> list[dict]:
    print("\n=== agent ===")
    c = await connect(args)
    await c.send("session.update", session=session_cfg(args, "agent"))
    await c.wait("session.updated")
    out = []
    if args.warmup:
        print("-- warm-up (not counted: STT/LLM/TTS load on first use)")
        await agent_once(c, load_wav(testset(7)[0]), "warmup")
    for i in args.files:
        f, _ = testset(i)
        print(f"-- file {f.name}")
        out.append(await agent_once(c, load_wav(f), "agent"))
    await c.close()
    return out


async def scenario_switch(args) -> list[dict]:
    print("\n=== switch: transcription -> agent -> transcription (one session) ===")
    c = await connect(args)
    out = []
    files = [testset(i) for i in (args.files * 3)[:3]]
    await c.send("session.update", session=session_cfg(args, "transcription"))
    await c.wait("session.updated")
    out.append(await transcribe_once(c, load_wav(files[0][0]), files[0][1], "switch/1-transcription"))
    t = c.now()
    await c.send("session.update", session=session_cfg(args, "agent"))
    await c.wait("session.updated", since=t)
    out.append(await agent_once(c, load_wav(files[1][0]), "switch/2-agent"))
    t = c.now()
    n_resp = len(c.of("response.created"))
    await c.send("session.update", session={"mode": "transcription"})
    await c.wait("session.updated", since=t)
    out.append(await transcribe_once(c, load_wav(files[2][0]), files[2][1], "switch/3-transcription"))
    out[-1]["no_response_after_switch_back"] = len(c.of("response.created")) == n_resp
    await c.close()
    return out


async def scenario_bargein(args) -> list[dict]:
    print("=== barge-in ===")
    c = await connect(args)
    await c.send("session.update", session=session_cfg(args, "agent"))
    await c.wait("session.updated")
    if args.warmup:
        print("-- warm-up (not counted)")
        await agent_once(c, load_wav(testset(7)[0]), "warmup")
    f1, f2 = testset(args.files[0])[0], testset(args.files[-1] + 1)[0]
    t_in = c.now()
    # short tail: the answer starts while the client is still "listening"
    await c.speak(load_wav(f1), tail_s=args.silence_ms / 1000 + 0.1)
    await c.wait("response.text.delta", since=t_in, timeout=60)          # the agent is talking...
    t_barge = c.now()
    await c.speak(load_wav(f2)[: SR * 3], tail_s=0.2)                    # ...and the user talks over it
    res = {"scenario": "bargein"}
    try:
        t_c, canc = await c.wait("response.cancelled", since=t_barge - 1, timeout=5)
        started = [t for t, _ in c.of("input_audio_buffer.speech_started", t_barge)]
        done = [e for t, e in c.of("response.done", t_barge - 1000) if e["response"]["status"] == "cancelled"]
        res.update(cancelled=True, reason=canc["reason"],
                   cancel_after_speech_started_ms=round(t_c - started[0]) if started else None,
                   speech_started_after_user_began_ms=round(started[0] - t_barge) if started else None,
                   done_status=done[0]["response"]["status"] if done else None)
    except TimeoutError:
        res["cancelled"] = False
        res["note"] = "the response had already finished before the user spoke (LLM/TTS faster than the barge-in)"
    await c.close()
    return [res]


def summarize(rows: list[dict]):
    print("\n=== summary ===")
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))
    tr = [r for r in rows if "wer" in r]
    ag = [r for r in rows if "ttfb_ms" in r and r.get("ttfb_ms") is not None]
    med = lambda v: sorted(v)[len(v) // 2] if v else None
    if tr:
        print(f"transcription: n={len(tr)} WER mean={sum(r['wer'] for r in tr) / len(tr):.3f} "
              f"first_partial median={med([r['first_partial_ms'] for r in tr if r['first_partial_ms'] is not None])} ms "
              f"stt_ms median={med([r['stt_ms'] for r in tr])} "
              f"final-after-VAD-stop median={med([r['final_after_vad_stop_ms'] for r in tr])} ms")
    if ag:
        print(f"agent: n={len(ag)} stt_ms={med([r['stt_ms'] for r in ag])} llm_ms={med([r['llm_ms'] for r in ag])} "
              f"llm_first_ms={med([r['llm_first_ms'] for r in ag if r['llm_first_ms'] is not None])} "
              f"ttfb_ms={med([r['ttfb_ms'] for r in ag])} tts_ms={med([r['tts_ms'] for r in ag])} "
              f"first-audio-after-speech-end={med([r['first_audio_after_speech_end_ms'] for r in ag if r['first_audio_after_speech_end_ms'] is not None])} ms")


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="ws://127.0.0.1:8700/v1/realtime")
    ap.add_argument("--scenario", default="all", choices=["all", "transcription", "agent", "switch", "bargein"])
    ap.add_argument("--file", type=int, nargs="+", default=None,
                    help="indices into stt-testset/refs.tsv (default: 0 1 2 for transcription, 9 13 14 for the rest - "
                         "single-utterance clips even at 600 ms silence)")
    ap.add_argument("--stt"), ap.add_argument("--tts"), ap.add_argument("--voice"), ap.add_argument("--llm")
    ap.add_argument("--silence-ms", type=int, default=1000, help="VAD end-of-speech silence (default 1000)")
    ap.add_argument("--no-warmup", dest="warmup", action="store_false", help="skip the warm-up turn")
    ap.add_argument("--quiet", action="store_true", help="do not print every event")
    ap.add_argument("--json", help="write the summary rows to this file")
    args = ap.parse_args()
    args.files = args.file
    global TAIL
    TAIL = tail(args)
    if args.quiet:
        Client._print = staticmethod(lambda t, ev: None)
    sc = {"transcription": scenario_transcription, "agent": scenario_agent, "switch": scenario_switch,
          "bargein": scenario_bargein}
    names = list(sc) if args.scenario == "all" else [args.scenario]
    rows: list[dict] = []
    for n in names:
        args.files = args.file or ([0, 1, 2] if n == "transcription" else [9, 13, 14])
        try:
            rows += await sc[n](args)
        except Exception as e:                      # keep going; report at the end
            print(f"!! scenario {n} failed: {type(e).__name__}: {e}")
            rows.append({"scenario": n, "error": f"{type(e).__name__}: {e}"})
    summarize(rows)
    if args.json:
        Path(args.json).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    sys.exit(1 if any("error" in r for r in rows) else 0)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
