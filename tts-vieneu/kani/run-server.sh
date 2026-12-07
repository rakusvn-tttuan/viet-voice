#!/usr/bin/env bash
# kani-tts-370m-vie - server OpenAI-compatible (CPU, PyTorch fp32) tai 127.0.0.1:8605 (RTF ~8-13, rat cham)
cd "$(dirname "$0")"
export UV_CACHE_DIR=/home/tuan/workspace/viet-voice/.uv-cache HF_HOME=/home/tuan/workspace/viet-voice/.hf-cache
export TORCH_HOME=/home/tuan/workspace/viet-voice/.torch-cache PIP_CACHE_DIR=/home/tuan/workspace/viet-voice/.pip-cache
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore
export PYTHONPATH=. PORT=8605 NT=${NT:-8}
exec .venv/bin/python serve.py
