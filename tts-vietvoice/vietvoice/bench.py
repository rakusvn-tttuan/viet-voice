import sys, time, os, json, threading
import numpy as np, soundfile as sf, psutil
import vv_patch
from vietvoicetts import TTSApi, ModelConfig
S = ["Chào bạn, Claude đã hoàn thành công việc. Mời bạn kiểm tra kết quả.",
     "Hôm nay chỉ số VN-Index tăng 12,5 điểm, thanh khoản đạt hơn 20 nghìn tỷ đồng.",
     "Tôi vừa chạy xong bản build, có ba test bị lỗi trong module thanh toán, bạn xem giúp nhé."]
threads = int(os.environ.get("THREADS", "0"))
nfe = int(os.environ.get("NFE", "32"))
tag = os.environ.get("TAG", "")
proc = psutil.Process(); peak = [0]
def mon():
    while True:
        peak[0] = max(peak[0], proc.memory_info().rss); time.sleep(0.05)
threading.Thread(target=mon, daemon=True).start()
t = time.time()
cfg = ModelConfig(model_cache_dir="/home/tuan/workspace/viet-voice/tts-vietvoice/vietvoice/cache", intra_op_num_threads=threads, nfe_step=nfe)
api = TTSApi(cfg); api.engine
load = time.time() - t
kw = dict(gender="female", area="northern", group="news", emotion="neutral")
api.synthesize("Xin chào.", **kw)  # warm-up
rows = []
for i, s in enumerate(S, 1):
    t = time.time(); a, _ = api.synthesize(s, output_path=f"out/s{i}{tag}.wav", **kw); el = time.time() - t
    a = np.asarray(a).squeeze(); d = len(a) / cfg.sample_rate
    rows.append((i, el, d, el / d))
    print(f"s{i}: synth={el:.2f}s audio={d:.2f}s RTF={el/d:.2f}", flush=True)
print(json.dumps(dict(load=load, threads=threads, nfe=nfe, peak_mb=peak[0] / 1e6, sr=cfg.sample_rate)))
