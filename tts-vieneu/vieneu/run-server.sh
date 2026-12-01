#!/usr/bin/env bash
# VieNeu-TTS v3 Turbo - server OpenAI-compatible (CPU, ONNX) tai 127.0.0.1:8601
cd "$(dirname "$0")/repo"
export UV_CACHE_DIR=F:/tmp/viet-voice/.uv-cache HF_HOME=F:/tmp/viet-voice/.hf-cache
export TORCH_HOME=F:/tmp/viet-voice/.torch-cache PIP_CACHE_DIR=F:/tmp/viet-voice/.pip-cache
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONIOENCODING=utf-8
export VIENEU_BACKEND=onnx VIENEU_PRECISION=${VIENEU_PRECISION:-fp32} HOST=127.0.0.1 PORT=8601
exec ../.venv/Scripts/python.exe -m apps.openai_speech
