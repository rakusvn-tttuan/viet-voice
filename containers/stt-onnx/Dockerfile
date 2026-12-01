# Build (context = gốc repo):  docker build -f containers/stt-onnx/Dockerfile -t viet-voice/stt-onnx:cpu [--build-arg BAKE_MODELS=1] .
ARG PY_IMAGE=python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
FROM ${PY_IMAGE} AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1             HF_HOME=/models/hf XDG_CACHE_HOME=/models/cache TORCH_HOME=/models/torch HF_HUB_DISABLE_TELEMETRY=1     OMP_NUM_THREADS=8
COPY containers/common/ /app/common/
RUN useradd -u 1000 -m -d /home/app app && mkdir -p /models /app/stt /app/hub /app/wyoming && chown -R app:app /models /app
COPY containers/stt-onnx/requirements.lock /tmp/requirements.lock
RUN pip install -r /tmp/requirements.lock && rm /tmp/requirements.lock
COPY hub/stt_serve.py /app/hub/stt_serve.py
COPY stt/engines.py /app/stt/engines.py
USER app
# Model KHÔNG nằm trong image (volume `models`). BAKE_MODELS=1 tải sẵn vào /models trong image
# (volume mới tạo sẽ được khởi tạo từ nội dung này).
ARG BAKE_MODELS=0
RUN if [ "$BAKE_MODELS" = 1 ]; then python /app/common/prefetch.py stt-onnx; fi
EXPOSE 8611
CMD ["python", "/app/common/entry.py", "/app/hub/stt_serve.py", "--port", "8611", "--engines", "gipformer,gipformer-int8,vietasr"]
