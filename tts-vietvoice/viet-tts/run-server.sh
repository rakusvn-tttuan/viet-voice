#!/usr/bin/env bash
# viet-tts, cổng 127.0.0.1:8603 (container python:3.10-slim, foreground; Ctrl+C / kill để tắt).
# Container không pip được (SSL inspection) nên mount site-packages Linux tải sẵn trong linux-site/.
cd "$(dirname "$0")"
docker rm -f viettts-8603 >/dev/null 2>&1
export MSYS_NO_PATHCONV=1
docker run --rm --name viettts-8603 -p 127.0.0.1:8603:8603 \
  -e PYTHONPATH=/work/linux-site:/work/repo -e PYTHONUTF8=1 -e PYTHONIOENCODING=utf-8 -e PYTHONUNBUFFERED=1 \
  -e HF_HOME=/work/hf -e OMP_NUM_THREADS=${THREADS:-8} -e THREADS=${THREADS:-8} -e VOICE=${VOICE:-cdteam} \
  -v "$(pwd -W):/work" -w /work python:3.10-slim python serve.py &
PID=$!
trap 'docker stop viettts-8603 >/dev/null 2>&1; kill $PID 2>/dev/null' INT TERM EXIT
# chờ /health 200 (nạp model ~30s) rồi mới báo sẵn sàng
for i in $(seq 1 120); do
  curl -fs http://127.0.0.1:8603/health >/dev/null 2>&1 && { echo "READY http://127.0.0.1:8603"; break; }
  sleep 2
done
wait $PID
