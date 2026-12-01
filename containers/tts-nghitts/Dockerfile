# Build (context = gốc repo):  docker build -f containers/tts-nghitts/Dockerfile -t viet-voice/tts-nghitts:cpu [--build-arg BAKE_MODELS=1] .
ARG PY_IMAGE=python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
FROM ${PY_IMAGE} AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1             HF_HOME=/models/hf XDG_CACHE_HOME=/models/cache TORCH_HOME=/models/torch HF_HUB_DISABLE_TELEMETRY=1     OMP_NUM_THREADS=8
COPY containers/common/ /app/common/
RUN useradd -u 1000 -m -d /home/app app && mkdir -p /models /app/stt /app/hub /app/wyoming && chown -R app:app /models /app
# Proxy OpenAI-compatible -> container wyoming-zip (image upstream ghcr.io/luuquangvu/wyoming-vietnamese giữ model NghiTTS).
RUN pip install wyoming==1.11.0
COPY wyoming/serve.py wyoming/wyoming_client.py /app/wyoming/
ENV WYOMING_MAP="127.0.0.1:10300=wyoming-zip:10300"
USER app
EXPOSE 8604
CMD ["python", "/app/common/entry.py", "/app/wyoming/serve.py", "--port", "8604", "--wyoming-port", "10300"]
