# Build (context = gốc repo):  docker build -f containers/stt-wyoming/Dockerfile -t viet-voice/stt-wyoming:cpu [--build-arg BAKE_MODELS=1] .
ARG PY_IMAGE=python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
FROM ${PY_IMAGE} AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1             HF_HOME=/models/hf XDG_CACHE_HOME=/models/cache TORCH_HOME=/models/torch HF_HUB_DISABLE_TELEMETRY=1     OMP_NUM_THREADS=8
COPY containers/common/ /app/common/
RUN useradd -u 1000 -m -d /home/app app && mkdir -p /models /app/stt /app/hub /app/wyoming && chown -R app:app /models /app
# Chỉ là cầu nối: nhận WAV qua HTTP, nói Wyoming với các container wyoming-zip / wyoming-gip (image upstream giữ model).
RUN pip install wyoming==1.11.0 soundfile==0.14.0 numpy==2.5.5
COPY hub/stt_serve.py /app/hub/stt_serve.py
COPY wyoming/wyoming_client.py /app/wyoming/wyoming_client.py
ENV WYOMING_DIR=/app/wyoming \
    WYOMING_MAP="127.0.0.1:10300=wyoming-zip:10300;127.0.0.1:10301=wyoming-gip:10300"
USER app
EXPOSE 8613
CMD ["python", "/app/common/entry.py", "/app/hub/stt_serve.py", "--port", "8613", "--engines", "wyoming-zipformer=10300,wyoming-gipformer=10301"]
