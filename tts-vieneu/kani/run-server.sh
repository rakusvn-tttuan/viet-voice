#!/usr/bin/env bash
# kani-tts-370m-vie - server OpenAI-compatible (CPU, PyTorch fp32) tai 127.0.0.1:8605 (RTF ~8-13, rat cham)
cd "$(dirname "$0")"
export UV_CACHE_DIR=F:/tmp/viet-voice/.uv-cache HF_HOME=F:/tmp/viet-voice/.hf-cache
export TORCH_HOME=F:/tmp/viet-voice/.torch-cache PIP_CACHE_DIR=F:/tmp/viet-voice/.pip-cache
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore
export PYTHONPATH=. PORT=8605 NT=${NT:-8}
exec .venv/Scripts/python.exe serve.py
