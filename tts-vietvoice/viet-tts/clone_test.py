import sys, time
sys.path.insert(0, "repo")
import torch, soundfile as sf
torch.set_num_threads(8)
from viettts.tts import TTS
from viettts.utils.file_utils import load_prompt_speech_from_file
tts = TTS(model_dir="models")
T = "Chào bạn, Claude đã hoàn thành công việc. Mời bạn kiểm tra kết quả."
# 1) clone từ file wav ngoài (ref của VietVoice, 24 kHz mono)
# 2) một giọng nữ khác để so sánh
for name, path in [("clone_ref", "/work/ref_sample.wav"), ("voice_quynh", "repo/samples/quynh.wav")]:
    p = load_prompt_speech_from_file(path)
    t = time.time(); w = tts.tts_to_wav(T, p, 1.0); el = time.time() - t
    sf.write(f"out/{name}.wav", w, 22050)
    print(f"RESULT {name} synth={el:.1f}s audio={len(w)/22050:.2f}s RTF={el/(len(w)/22050):.2f}", flush=True)
