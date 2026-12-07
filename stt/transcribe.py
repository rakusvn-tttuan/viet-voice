# /// script
# requires-python = ">=3.9"
# ///
"""Dùng chung: uv run transcribe.py <engine> <file.wav>  -> in transcript ra stdout.
engine = gipformer | gipformer-int8 | gipformer-v1 | vietasr | phowhisper-<tiny|base|small|medium|large> | phoasr | chunkformer
Chạy engine trong venv riêng (venv-onnx / venv-torch) cạnh file này; thư viện: from engines import load."""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ONNX = {"gipformer", "gipformer-int8", "gipformer-v1", "vietasr"}
if len(sys.argv) != 3:
    sys.exit(__doc__)
eng, wav = sys.argv[1], os.path.abspath(sys.argv[2])
venv = "venv-onnx" if eng in ONNX else "venv-torch"
env = dict(os.environ, UV_CACHE_DIR="/home/tuan/workspace/viet-voice/.uv-cache", HF_HOME="/home/tuan/workspace/viet-voice/.hf-cache",
           TORCH_HOME="/home/tuan/workspace/viet-voice/.torch-cache", PYTHONIOENCODING="utf-8")
py = os.path.join(HERE, venv, "Scripts" if os.name == "nt" else "bin", "python" + (".exe" if os.name == "nt" else ""))
r = subprocess.run([py, os.path.join(HERE, "engines.py"), eng, wav], env=env, stdout=subprocess.PIPE, text=True, encoding="utf-8")
sys.stdout.write(r.stdout.strip().splitlines()[-1] + "\n" if r.stdout.strip() else "")
sys.exit(r.returncode)
