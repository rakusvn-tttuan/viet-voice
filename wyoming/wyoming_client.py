"""Client Wyoming cho wyoming-vietnamese: STT (WER + RTF) và TTS (wav + RTF).

  python wyoming_client.py info  --port 10300
  python wyoming_client.py stt   --port 10300 [--name zipformer] [--dir ../stt-testset]
  python wyoming_client.py tts   --port 10300 [--voice "Ngọc Huyền (mới)"] [--tag a]
"""
import argparse, asyncio, json, re, time, wave, pathlib, unicodedata
from wyoming.client import AsyncTcpClient
from wyoming.event import Event
from wyoming.info import Describe, Info
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioStart, AudioChunk, AudioStop
from wyoming.tts import Synthesize, SynthesizeVoice

HERE = pathlib.Path(__file__).parent
SENTENCES = [
    "Chào bạn, Claude đã hoàn thành công việc. Mời bạn kiểm tra kết quả.",
    "Hôm nay chỉ số VN-Index tăng 12,5 điểm, thanh khoản đạt hơn 20 nghìn tỷ đồng.",
    "Tôi vừa chạy xong bản build, có ba test bị lỗi trong module thanh toán, bạn xem giúp nhé.",
]

def norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

async def get_info(host, port) -> Info:
    async with AsyncTcpClient(host, port) as c:
        await c.write_event(Describe().event())
        while (ev := await c.read_event()) is not None:
            if Info.is_type(ev.type):
                return Info.from_event(ev)

NORMALIZE = 0.0  # >0: chuẩn hoá peak về mức này (0..1) trước khi gửi

async def transcribe(host, port, wav_path, name=None, chunk_ms=100):
    # đọc bằng soundfile: wav của bộ test có thể là float32 (wave stdlib không đọc được) -> int16 mono
    import soundfile as sf
    x, rate = sf.read(str(wav_path), dtype="float32", always_2d=True)
    x = x[:, 0]
    if NORMALIZE > 0 and abs(x).max() > 0: x = x * (NORMALIZE / abs(x).max())
    x = (x * 32767).clip(-32768, 32767); width, ch = 2, 1
    if rate != 16000:  # Wyoming ASR chuẩn 16 kHz mono 16-bit
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(rate, 16000)
        x = resample_poly(x, 16000 // g, rate // g); rate = 16000
    x = x.clip(-32768, 32767).astype("int16")
    pcm = x.tobytes()
    dur = len(pcm) / (rate * width * ch)
    step = int(rate * width * ch * chunk_ms / 1000)
    async with AsyncTcpClient(host, port) as c:
        t0 = time.perf_counter()
        await c.write_event(Transcribe(name=name, language="vi").event())
        await c.write_event(AudioStart(rate=rate, width=width, channels=ch).event())
        for i in range(0, len(pcm), step):
            await c.write_event(AudioChunk(rate=rate, width=width, channels=ch, audio=pcm[i:i+step]).event())
        await c.write_event(AudioStop().event())
        t_sent = time.perf_counter()
        while (ev := await c.read_event()) is not None:
            if Transcript.is_type(ev.type):
                t1 = time.perf_counter()
                return Transcript.from_event(ev).text, dur, t1 - t0, t1 - t_sent
    raise RuntimeError("không nhận được Transcript")

async def synthesize(host, port, text, voice=None):
    v = SynthesizeVoice(name=voice) if voice else None
    pcm = bytearray(); fmt = None; first = None
    async with AsyncTcpClient(host, port) as c:
        t0 = time.perf_counter()
        await c.write_event(Synthesize(text=text, voice=v).event())
        while (ev := await c.read_event()) is not None:
            if AudioStart.is_type(ev.type):
                a = AudioStart.from_event(ev); fmt = (a.rate, a.width, a.channels)
            elif AudioChunk.is_type(ev.type):
                if first is None: first = time.perf_counter() - t0
                pcm += AudioChunk.from_event(ev).audio
            elif AudioStop.is_type(ev.type):
                break
            elif ev.type == "error":
                raise RuntimeError(f"Wyoming error: {ev.data}")
        total = time.perf_counter() - t0
    if fmt is None: raise RuntimeError("không có AudioStart")
    return bytes(pcm), fmt, total, first or total

def save_wav(path, pcm, fmt):
    rate, width, ch = fmt
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(ch); w.setsampwidth(width); w.setframerate(rate); w.writeframes(pcm)

def cmd_info(a):
    info = asyncio.run(get_info(a.host, a.port))
    for p in info.asr:
        print("ASR", p.name, [(m.name, m.languages) for m in p.models])
    for p in info.tts:
        print("TTS", p.name, [(v.name, v.languages) for v in p.voices])

def cmd_stt(a):
    from jiwer import wer
    d = pathlib.Path(a.dir)
    refs = [l.rstrip("\n").split("\t", 1) for l in (d / "refs.tsv").read_text(encoding="utf-8").splitlines() if l.strip()]
    info = asyncio.run(get_info(a.host, a.port))
    name = a.name or (info.asr[0].models[0].name if info.asr and info.asr[0].models else None)
    print(f"STT model: {name}")
    asyncio.run(transcribe(a.host, a.port, d / refs[0][0], name))  # warm-up (kết quả bỏ)
    rows, R, H, tdur, tproc = [], [], [], 0.0, 0.0
    for f, ref in refs:
        hyp, dur, tt, tp = asyncio.run(transcribe(a.host, a.port, d / f, name))
        w = wer(norm(ref), norm(hyp)); R.append(norm(ref)); H.append(norm(hyp))
        tdur += dur; tproc += tp
        rows.append(dict(file=f, dur=round(dur, 2), proc_s=round(tp, 3), rtf=round(tp / dur, 3), wer=round(w, 3), ref=ref, hyp=hyp))
        print(f"{f[:14]:14} dur={dur:5.2f}s proc={tp:.2f}s rtf={tp/dur:.3f} wer={w:.2f}\n   REF: {ref}\n   HYP: {hyp}")
    tot = wer(R, H)
    print(f"\nTỔNG: {len(rows)} câu, {tdur:.1f}s audio, WER={tot:.3f}, RTF={tproc/tdur:.3f} (tính từ lúc gửi xong audio tới khi có transcript)")
    out = HERE / "out" / f"stt_{a.tag or name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(dict(model=name, wer=tot, rtf=tproc / tdur, audio_s=tdur, rows=rows), ensure_ascii=False, indent=1), encoding="utf-8")

def cmd_tts(a):
    info = asyncio.run(get_info(a.host, a.port))
    voices = [v.name for p in info.tts for v in p.voices]
    voice = a.voice or (voices[0] if voices else None)
    print(f"TTS voice: {voice}  (có: {voices})")
    asyncio.run(synthesize(a.host, a.port, "Xin chào, đây là câu khởi động.", voice))  # warm-up
    res = []
    for i, s in enumerate(SENTENCES, 1):
        pcm, fmt, tt, first = asyncio.run(synthesize(a.host, a.port, s, voice))
        dur = len(pcm) / (fmt[0] * fmt[1] * fmt[2])
        name = f"s{i}.wav" if not a.tag else f"{a.tag}_s{i}.wav"
        save_wav(HERE / "out" / name, pcm, fmt)
        res.append(dict(file=name, rate=fmt[0], dur=round(dur, 2), total_s=round(tt, 3), first_audio_s=round(first, 3), rtf=round(tt / dur, 3)))
        print(res[-1])
    print(f"RTF trung bình = {sum(r['total_s'] for r in res)/sum(r['dur'] for r in res):.3f}")
    (HERE / "out" / f"tts_{a.tag or 'default'}.json").write_text(json.dumps(dict(voice=voice, rows=res), ensure_ascii=False, indent=1), encoding="utf-8")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["info", "stt", "tts"])
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=10300)
    ap.add_argument("--normalize", type=float, default=0.0, help="peak-normalize wav STT về mức này (vd 0.7)")
    ap.add_argument("--name"); ap.add_argument("--voice"); ap.add_argument("--tag")
    ap.add_argument("--dir", default=str(HERE.parent / "stt-testset"))
    a = ap.parse_args()
    NORMALIZE = a.normalize
    {"info": cmd_info, "stt": cmd_stt, "tts": cmd_tts}[a.cmd](a)
