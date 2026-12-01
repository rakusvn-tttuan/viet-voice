import os, sys, time, json, threading, psutil
precision = sys.argv[1] if len(sys.argv) > 1 else "fp32"
mode = sys.argv[2] if len(sys.argv) > 2 else "v3turbo"
tag = f"{mode}-{precision}"
from vieneu import Vieneu
import numpy as np
proc = psutil.Process(); peak = [0]
def mon():
    while True:
        peak[0] = max(peak[0], proc.memory_info().rss); time.sleep(0.1)
threading.Thread(target=mon, daemon=True).start()
S = ["Chào bạn, Claude đã hoàn thành công việc. Mời bạn kiểm tra kết quả.",
     "Hôm nay chỉ số VN-Index tăng 12,5 điểm, thanh khoản đạt hơn 20 nghìn tỷ đồng.",
     "Tôi vừa chạy xong bản build, có ba test bị lỗi trong module thanh toán, bạn xem giúp nhé."]
t0 = time.time()
kw = {"mode": mode}
if mode == "v3turbo": kw["precision"] = precision
tts = Vieneu(**kw)
load = time.time() - t0
sr = getattr(tts, "sample_rate", 48000)
voices = tts.list_preset_voices()
print("load", load, "sr", sr, "voices", len(voices)); print(voices)
os.makedirs("out", exist_ok=True)
res = {"tag": tag, "load_s": load, "sr": sr, "n_voices": len(voices), "threads": os.cpu_count(), "runs": []}
def run(text, name, **k):
    t = time.time(); a = tts.infer(text, **k); el = time.time() - t
    a = np.asarray(a); d = len(a) / sr; tts.save(a, f"out/{name}.wav")
    r = {"name": name, "synth_s": round(el, 2), "audio_s": round(d, 2), "rtf": round(el / d, 3) if d else None, "peak": float(np.abs(a).max()) if len(a) else 0}
    print(r); res["runs"].append(r); return r
run(S[0], f"warmup-{tag}")
for i, s in enumerate(S, 1): run(s, f"s{i}-{tag}")
res["peak_ram_mb"] = round(peak[0] / 2**20)
json.dump(res, open(f"out/bench-{tag}.json", "w"), ensure_ascii=False, indent=1)
print("peak RAM MB", res["peak_ram_mb"])
