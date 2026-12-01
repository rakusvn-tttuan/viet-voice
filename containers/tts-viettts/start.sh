#!/bin/sh
# Tải model (~2,2 GB) vào volume lần đầu, rồi chạy server. TLS giữ nguyên (cần CA công ty nếu có SSL inspection).
set -e
M=/models/viettts
if [ ! -s "$M/config.yaml" ]; then
  python -c "from huggingface_hub import snapshot_download; snapshot_download('dangvansam/viet-tts', local_dir='$M')"
fi
exec python /app/common/entry.py /work/serve.py
