#!/usr/bin/env bash
# Sinh containers/engines.compose.yaml từ engines.yaml (gốc repo): url -> tên service compose, start/stop -> null,
# bỏ khối workers (supervisor chạy venv Windows), llm -> Ollama trên host. Chạy lại khi engines.yaml đổi.
set -euo pipefail
cd "$(dirname "$0")"
sed -E \
 -e 's#http://127.0.0.1:8601#http://tts-vieneu:8601#; s#http://127.0.0.1:8602#http://tts-vietvoice:8602#; s#http://127.0.0.1:8603#http://tts-viettts:8603#; s#http://127.0.0.1:8604#http://tts-nghitts:8604#; s#http://127.0.0.1:8605#http://tts-kani:8605#' \
 -e 's#http://127.0.0.1:8611#http://stt-onnx:8611#; s#http://127.0.0.1:8612#http://stt-torch:8612#; s#http://127.0.0.1:8613#http://stt-wyoming:8613#' \
 -e 's#^(  start:).*#\1 null#; s#^  stop:.*#  stop: null#' \
 -e 's#http://127.0.0.1:11435/v1 .*#http://host.docker.internal:11435/v1   \# Ollama (container ollama-bench) trên host#' \
 ../engines.yaml |
awk '/^# STT worker processes/{skip=1} /^llm:/{skip=0} !skip' |
sed '1s/.*/# SINH TỪ ..\/engines.yaml bằng gen-engines-compose.sh — url theo tên service compose, start\/stop = null (compose quản lý container, không dùng supervisor)./' \
 > engines.compose.yaml
echo "ghi engines.compose.yaml"
