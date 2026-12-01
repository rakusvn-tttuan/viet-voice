# Build (context = gốc repo):  docker build -f containers/stt-torch/Dockerfile -t viet-voice/stt-torch:cpu [--build-arg BAKE_MODELS=1] .
ARG PY_IMAGE=python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
FROM ${PY_IMAGE} AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1             HF_HOME=/models/hf XDG_CACHE_HOME=/models/cache TORCH_HOME=/models/torch HF_HUB_DISABLE_TELEMETRY=1     OMP_NUM_THREADS=8
COPY containers/common/ /app/common/
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libsndfile1 ffmpeg \
 && rm -rf /var/lib/apt/lists/*
RUN useradd -u 1000 -m -d /home/app app && mkdir -p /models /app/stt /app/hub /app/wyoming && chown -R app:app /models /app
# PyTorch bản CPU (không kéo CUDA), rồi các gói đã ghim (từ venv đã chạy được trên máy dev).
RUN pip install torch==2.15.0 torchaudio==2.11.1 --index-url https://download.pytorch.org/whl/cpu
COPY containers/stt-torch/requirements.lock /tmp/requirements.lock
RUN pip install -r /tmp/requirements.lock && pip install --no-deps chunkformer==1.2.2 && rm /tmp/requirements.lock
COPY hub/stt_serve.py /app/hub/stt_serve.py
COPY stt/engines.py /app/stt/engines.py
USER app
# Model KHÔNG nằm trong image (volume `models`). BAKE_MODELS=1 tải sẵn vào /models trong image
# (volume mới tạo sẽ được khởi tạo từ nội dung này).
ARG BAKE_MODELS=0
RUN if [ "$BAKE_MODELS" = 1 ]; then python /app/common/prefetch.py stt-torch; fi
EXPOSE 8612
CMD ["python", "/app/common/entry.py", "/app/hub/stt_serve.py", "--port", "8612", "--engines", "phowhisper-tiny,phowhisper-base,phowhisper-small,phoasr,chunkformer"]
