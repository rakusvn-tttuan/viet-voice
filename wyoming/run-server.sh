#!/usr/bin/env bash
# Cần container wyoming-a đang chạy:  docker compose up -d wyoming-a   (cổng 10300)
export UV_CACHE_DIR=/home/tuan/workspace/viet-voice/.uv-cache HF_HOME=/home/tuan/workspace/viet-voice/.hf-cache TORCH_HOME=/home/tuan/workspace/viet-voice/.torch-cache PIP_CACHE_DIR=/home/tuan/workspace/viet-voice/.pip-cache
cd "$(dirname "$0")"
exec .venv/bin/python serve.py --port 8604 --wyoming-port 10300
