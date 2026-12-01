#!/bin/bash
# Chạy lần lượt toàn bộ benchmark STT (tuần tự để RTF không bị chồng CPU lẫn nhau)
cd "$(dirname "$0")"
export UV_CACHE_DIR=F:/tmp/viet-voice/.uv-cache HF_HOME=F:/tmp/viet-voice/.hf-cache TORCH_HOME=F:/tmp/viet-voice/.torch-cache PIP_CACHE_DIR=F:/tmp/viet-voice/.pip-cache
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONIOENCODING=utf-8 STT_THREADS=${STT_THREADS:-8}
for e in gipformer-int8 gipformer gipformer-v1 vietasr; do venv-onnx/Scripts/python.exe bench.py $e 2>&1 | tail -1; done
for e in phowhisper-tiny phowhisper-base phowhisper-small phoasr chunkformer; do venv-torch/Scripts/python.exe bench.py $e 2>&1 | tail -1; done
echo ALLDONE
