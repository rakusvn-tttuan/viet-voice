# Build (context = gốc repo):  docker build -f containers/tts-vieneu/Dockerfile -t viet-voice/tts-vieneu:cpu [--build-arg BAKE_MODELS=1] .
ARG PY_IMAGE=python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
FROM ${PY_IMAGE} AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1             HF_HOME=/models/hf XDG_CACHE_HOME=/models/cache TORCH_HOME=/models/torch HF_HUB_DISABLE_TELEMETRY=1     OMP_NUM_THREADS=8
COPY containers/common/ /app/common/
# --- stage lấy mã nguồn upstream đúng commit (xem upstream.tsv); git không nằm trong image cuối
FROM base AS src
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
ARG REPO_URL=https://github.com/pnnbao97/VieNeu-TTS
ARG REPO_COMMIT=2e3532f
RUN git clone --quiet "$REPO_URL" /src && git -C /src checkout --quiet "$REPO_COMMIT" && rm -rf /src/.git

FROM base
# Giống docker/Dockerfile.cpu của upstream: ONNX Runtime, không torch; cài từ uv.lock (--frozen).
RUN pip install uv==0.12.5
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/opt/vieneu/src:/opt/vieneu \
    VIENEU_BACKEND=onnx VIENEU_PRECISION=fp32 HOST=0.0.0.0 PORT=8601
COPY --from=src /src/pyproject.toml /src/uv.lock /src/README_PYPI.md /src/LICENSE /opt/vieneu/
WORKDIR /opt/vieneu
RUN uv sync --frozen --no-dev --no-install-project --no-build
COPY --from=src /src/src /opt/vieneu/src
COPY --from=src /src/apps /opt/vieneu/apps
COPY --from=src /src/config.yaml /opt/vieneu/config.yaml
COPY --from=src /src/examples/audio_ref /opt/vieneu/examples/audio_ref
RUN useradd -u 1000 -m -d /home/app app && mkdir -p /models /app/stt /app/hub /app/wyoming && chown -R app:app /models /app
USER app
# Model KHÔNG nằm trong image (volume `models`). BAKE_MODELS=1 tải sẵn vào /models trong image
# (volume mới tạo sẽ được khởi tạo từ nội dung này).
ARG BAKE_MODELS=0
RUN if [ "$BAKE_MODELS" = 1 ]; then python /app/common/prefetch.py tts-vieneu; fi
EXPOSE 8601
CMD ["python", "-m", "apps.openai_speech"]
