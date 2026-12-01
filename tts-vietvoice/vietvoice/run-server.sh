#!/usr/bin/env bash
# VietVoice-TTS, cổng 127.0.0.1:8602 (foreground). CPU: RTF ~8-35, chỉ dùng để thử, không realtime.
cd "$(dirname "$0")"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 THREADS=${THREADS:-8} NFE=${NFE:-8}
export UV_CACHE_DIR=F:/tmp/viet-voice/.uv-cache HF_HOME=F:/tmp/viet-voice/.hf-cache TORCH_HOME=F:/tmp/viet-voice/.torch-cache PIP_CACHE_DIR=F:/tmp/viet-voice/.pip-cache
exec .venv/Scripts/python.exe serve.py
