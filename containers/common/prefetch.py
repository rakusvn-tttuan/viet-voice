"""Tải model vào $HF_HOME / $XDG_CACHE_HOME (volume `models`). Dùng khi --build-arg BAKE_MODELS=1
hoặc chạy tay:  docker run --rm -v viet-voice_models:/models viet-voice/<service>:cpu python /app/common/prefetch.py <service>"""
import os, sys

t = sys.argv[1]
if t in ("stt-onnx", "stt-torch"):
    sys.path.insert(0, "/app/stt")
    from engines import load
    names = {"stt-onnx": ["gipformer", "gipformer-int8", "vietasr"],
             "stt-torch": ["phowhisper-tiny", "phowhisper-base", "phowhisper-small", "phoasr", "chunkformer"]}[t]
    for n in names:
        print("prefetch", n, flush=True)
        load(n)
elif t == "tts-vieneu":
    os.chdir("/opt/vieneu"); sys.path[:0] = ["/opt/vieneu", "/opt/vieneu/src"]
    from apps.openai_speech import engine
    engine()
elif t == "tts-viettts":
    from huggingface_hub import snapshot_download
    snapshot_download("dangvansam/viet-tts", local_dir="/models/viettts")
elif t in ("tts-kani", "tts-vietvoice"):
    d = {"tts-kani": "/app/kani", "tts-vietvoice": "/app"}[t]
    os.chdir(d); sys.path.insert(0, d)
    __import__("serve")  # serve.py nạp model ở mức module, chưa chạy server (có guard __main__)
else:
    sys.exit(f"không có model để tải cho {t}")
print("prefetch xong", t)
