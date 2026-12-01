import stubs, os, torch
import transformers as _t
_orig = _t.AutoModelForCausalLM.from_pretrained
_t.AutoModelForCausalLM.from_pretrained = classmethod(lambda cls, *a, **k: _orig(*a, **{**k, "dtype": torch.float32})) if os.environ.get("KANI_FP32") else _t.AutoModelForCausalLM.from_pretrained
import os, sys, time, json, threading, psutil, numpy as np, soundfile as sf, torch
sys.path.insert(0, "repo")
nt = int(os.environ.get("NT", "8")); torch.set_num_threads(nt)
from kani_vie.tts_core import Config, KaniModel, NemoAudioPlayer
from utils.normalize_text import VietnameseTTSNormalizer
proc = psutil.Process(); peak = [0]
def mon():
    while True:
        peak[0] = max(peak[0], proc.memory_info().rss); time.sleep(0.1)
threading.Thread(target=mon, daemon=True).start()
t0 = time.time(); cfg = Config(device_map="cpu"); player = NemoAudioPlayer(cfg); kani = KaniModel(cfg, player); load = time.time() - t0
norm = VietnameseTTSNormalizer()
S = ["Chào bạn, Claude đã hoàn thành công việc. Mời bạn kiểm tra kết quả.",
     "Hôm nay chỉ số VN-Index tăng 12,5 điểm, thanh khoản đạt hơn 20 nghìn tỷ đồng.",
     "Tôi vừa chạy xong bản build, có ba test bị lỗi trong module thanh toán, bạn xem giúp nhé."]
os.makedirs("out", exist_ok=True); runs = []
def run(name, text, spk):
    t = time.time(); a, _ = kani.run_model(norm.normalize(text), speaker_id=spk); el = time.time() - t
    a = np.asarray(a); sf.write(f"out/{name}.wav", a, 22050); d = len(a) / 22050
    r = dict(name=name, spk=spk, synth_s=round(el, 2), audio_s=round(d, 2), rtf=round(el / d, 3)); print(r, flush=True); runs.append(r)
run("warmup", S[0], "nam-mien-bac")
for i, s in enumerate(S, 1): run(f"s{i}", s, "nam-mien-bac")
for spk in ["nu-mien-bac", "nam-mien-nam", "nu-mien-nam"]: run(f"s1-{spk}", S[0], spk)
json.dump(dict(load_s=round(load, 1), threads=nt, peak_ram_mb=round(peak[0] / 2**20), runs=runs), open("out/bench.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("load", load, "peak MB", peak[0] / 2**20)
