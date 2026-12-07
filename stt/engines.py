"""Vietnamese STT engines. Run with the right venv (see transcribe.py).
load(engine) -> fn(path)->text. Threads: env STT_THREADS (default 8)."""
import os, sys
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING","1")
import warnings; warnings.filterwarnings("ignore")
THREADS = int(os.environ.get("STT_THREADS", "8"))
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
os.environ.setdefault("HF_HOME", "/home/tuan/workspace/viet-voice/.hf-cache")
HERE = os.path.dirname(os.path.abspath(__file__))
ONNX = {"gipformer", "gipformer-int8", "gipformer-v1", "vietasr"}

def venv_for(engine):
    return "venv-onnx" if engine in ONNX else "venv-torch"

def load(engine):
    if engine.startswith("gipformer"):
        import soundfile as sf, sherpa_onnx
        from huggingface_hub import hf_hub_download
        repo = "g-group-ai-lab/gipformer-68M-rnnt" if engine == "gipformer-v1" else "g-group-ai-lab/gipformer1.5-68M-rnnt"
        sfx = ".int8.onnx" if engine == "gipformer-int8" else ".onnx"
        p = {k: hf_hub_download(repo, k + sfx) for k in ("encoder", "decoder", "joiner")}
        p["tokens"] = hf_hub_download(repo, "tokens.txt")
        rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=p["encoder"], decoder=p["decoder"], joiner=p["joiner"], tokens=p["tokens"],
            num_threads=THREADS, sample_rate=16000, feature_dim=80, decoding_method="modified_beam_search")
        def run(path):
            x, sr = sf.read(path, dtype="float32")
            if x.ndim > 1: x = x.mean(axis=1)
            s = rec.create_stream(); s.accept_waveform(sr, x); rec.decode_streams([s])
            return s.result.text.strip()
        return run
    if engine == "vietasr":
        import vietasr
        pipe = vietasr.Pipeline.preset("transcribe")
        import soundfile as sf, tempfile
        def run(path):  # vietasr chỉ đọc WAV PCM16: đổi tạm nếu file là float
            x, sr = sf.read(path, dtype="float32")
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, "a.wav"); sf.write(p, x, sr, subtype="PCM_16")
                return pipe.transcribe(p).text.strip()
        return run
    if engine.startswith("phowhisper-") or engine == "phoasr":
        import torch, soundfile as sf
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        torch.set_num_threads(THREADS)
        repo = ("Qualcomm-AI-Research/PhoASR-whisper-small" if engine == "phoasr"
                else "vinai/PhoWhisper-" + engine.split("-", 1)[1])
        proc = WhisperProcessor.from_pretrained(repo)
        model = WhisperForConditionalGeneration.from_pretrained(repo).eval()
        def run(path):
            x, sr = sf.read(path, dtype="float32")
            if x.ndim > 1: x = x.mean(axis=1)
            feats = proc(x, sampling_rate=16000, return_tensors="pt").input_features
            with torch.inference_mode():
                ids = model.generate(feats, language="vi", task="transcribe", max_new_tokens=200)
            return proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
        return run
    if engine == "chunkformer":
        import imageio_ffmpeg, shutil
        d = os.path.join(HERE, ".ffmpeg"); os.makedirs(d, exist_ok=True)
        t = os.path.join(d, "ffmpeg.exe")
        if not os.path.exists(t): shutil.copy(imageio_ffmpeg.get_ffmpeg_exe(), t)
        os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]
        import torch
        torch.set_num_threads(THREADS)
        from pydub import AudioSegment
        _ff = AudioSegment.from_file
        import soundfile as _sf, numpy as _np
        def _from_file(p, *a, **k):
            if str(p).lower().endswith(".wav"):
                x, sr = _sf.read(str(p), dtype="float32", always_2d=True); x = (x * 32767).clip(-32768, 32767).astype("int16")
                return AudioSegment(data=x.tobytes(), sample_width=2, frame_rate=sr, channels=x.shape[1])
            return _ff(p, *a, **k)
        AudioSegment.from_file = staticmethod(_from_file)
        from chunkformer import ChunkFormerModel
        m = ChunkFormerModel.from_pretrained("khanhld/chunkformer-ctc-large-vie")
        def run(path):
            r = m.endless_decode(audio_path=path, chunk_size=64, left_context_size=128,
                                 right_context_size=128, total_batch_duration=14400, return_timestamps=False)
            if isinstance(r, (list, tuple)): r = " ".join(str(getattr(i, "get", lambda *_: i)("decode", i)) if isinstance(i, dict) else str(i) for i in r)
            return str(r).strip()
        return run
    raise SystemExit(f"unknown engine {engine}")

if __name__ == "__main__":
    print(load(sys.argv[1])(sys.argv[2]))
