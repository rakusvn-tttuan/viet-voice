#!/bin/bash
# Chạy lệnh trong container python:3.10-slim, mount site-packages Linux đã tải sẵn từ Windows
# (container bị SSL inspection nên không pip được trong container).
# Dùng: ./run-docker.sh python bench.py
#       ./run-docker.sh -p 8603:8603 python server.py   (cổng bind 127.0.0.1)
cd "$(dirname "$0")"
PORTS=""; [ "$1" = "-p" ] && { PORTS="-p 127.0.0.1:$2"; shift 2; }
MSYS_NO_PATHCONV=1 docker run --rm $PORTS -e PYTHONPATH=/work/linux-site:/work/repo \
  -e PYTHONUTF8=1 -e PYTHONUNBUFFERED=1 -e HF_HOME=/work/hf \
  -e OMP_NUM_THREADS=${THREADS:-8} -e THREADS=${THREADS:-8} -e VOICE=${VOICE:-cdteam} -e TAG=${TAG:-} \
  -v "$(pwd -W):/work" -w /work python:3.10-slim "$@"
