#!/usr/bin/env bash
# Cần container wyoming-a đang chạy:  docker compose up -d wyoming-a   (cổng 10300)
export UV_CACHE_DIR=F:/tmp/viet-voice/.uv-cache HF_HOME=F:/tmp/viet-voice/.hf-cache TORCH_HOME=F:/tmp/viet-voice/.torch-cache PIP_CACHE_DIR=F:/tmp/viet-voice/.pip-cache
cd "$(dirname "$0")"
exec .venv/Scripts/python.exe serve.py --port 8604 --wyoming-port 10300
