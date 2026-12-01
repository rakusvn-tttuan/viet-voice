import sys, time, os, json, threading
sys.path.insert(0, "repo")
import numpy as np, psutil, torch
import soundfile as sf
from viettts.tts import TTS
from viettts.utils.file_utils import load_prompt_speech_from_file, load_voices
S = ["Chào bạn, Claude đã hoàn thành công việc. Mời bạn kiểm tra kết quả.",
     "Hôm nay chỉ số VN-Index tăng 12,5 điểm, thanh khoản đạt hơn 20 nghìn tỷ đồng.",
     "Tôi vừa chạy xong bản build, có ba test bị lỗi trong module thanh toán, bạn xem giúp nhé."]
nt = int(os.environ.get("THREADS", "8")); torch.set_num_threads(nt)
voice_name = os.environ.get("VOICE", "cdteam"); tag = os.environ.get("TAG", "")
proc = psutil.Process(); peak = [0]
def mon():
    while True:
        peak[0] = max(peak[0], proc.memory_info().rss); time.sleep(0.05)
threading.Thread(target=mon, daemon=True).start()
t = time.time(); tts = TTS(model_dir="models"); load = time.time() - t
vm = load_voices("repo/samples")
print(list(vm)[:30])
prompt = load_prompt_speech_from_file(vm[voice_name])
tts.tts_to_wav("Xin chào.", prompt, 1.0)
for i, s in enumerate(S, 1):
    t = time.time(); w = tts.tts_to_wav(s, prompt, 1.0); el = time.time() - t
    sf.write(f"out/s{i}{tag}.wav", w, 22050); d = len(w) / 22050
    print(f"s{i}: synth={el:.2f}s audio={d:.2f}s RTF={el/d:.2f}", flush=True)
print(json.dumps(dict(load=load, threads=nt, peak_mb=peak[0] / 1e6, voice=voice_name)))
