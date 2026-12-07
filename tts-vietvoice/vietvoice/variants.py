import vv_patch, time, numpy as np, json
from vietvoicetts import TTSApi, ModelConfig
cfg = ModelConfig(model_cache_dir="/home/tuan/workspace/viet-voice/tts-vietvoice/vietvoice/cache", intra_op_num_threads=8, nfe_step=8)
api = TTSApi(cfg); api.engine
T = "Chào bạn, Claude đã hoàn thành công việc. Mời bạn kiểm tra kết quả."
RT = "Xin chào các anh chị và các bạn. Chào mừng các anh chị đến với podcast Hiếu TV. Trước khi bắt đầu, dành cho anh chị nào mới lần đầu đến podcast này."
runs = [(f"area_{a}", dict(gender="female", area=a, group="news")) for a in ["northern","central","southern"]]
runs += [(f"emo_{e}", dict(gender="female", area="northern", group="news", emotion=e)) for e in ["happy","sad","angry"]]
runs += [(f"style_{g}", dict(gender="male", area="southern", group=g, emotion="neutral")) for g in ["story","audiobook","interview"]]
runs += [("clone", dict(reference_audio="out/ref_sample.wav", reference_text=RT))]
res = []
for name, kw in runs:
    t = time.time()
    try:
        a, _ = api.synthesize(T, output_path=f"out/variants/{name}.wav", **kw)
        el = time.time() - t; d = np.asarray(a).squeeze().shape[0] / 24000
        res.append((name, round(el, 1), round(d, 2), round(el / d, 1))); print("RESULT", res[-1], flush=True)
    except Exception as e:
        print("RESULT", name, "ERR", e, flush=True)
