# Build (context = gốc repo):  docker build -f containers/tts-kani/Dockerfile -t viet-voice/tts-kani:cpu [--build-arg BAKE_MODELS=1] .
ARG PY_IMAGE=python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
FROM ${PY_IMAGE} AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1             HF_HOME=/models/hf XDG_CACHE_HOME=/models/cache TORCH_HOME=/models/torch HF_HUB_DISABLE_TELEMETRY=1     OMP_NUM_THREADS=8
COPY containers/common/ /app/common/
# --- stage lấy mã nguồn upstream đúng commit (xem upstream.tsv); git không nằm trong image cuối
FROM base AS src
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
ARG REPO_URL=https://github.com/pnnbao97/Kani-TTS-Vie
ARG REPO_COMMIT=d898cde
RUN git clone --quiet "$REPO_URL" /src && git -C /src checkout --quiet "$REPO_COMMIT" && rm -rf /src/.git

FROM base AS build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
RUN pip install torch==2.15.0 torchaudio==2.11.1 --index-url https://download.pytorch.org/whl/cpu
# NeMo chỉ cần phần codec TTS: cài --no-deps; texterrors/pyannote (ASR) được stubs.py giả lập
RUN pip install --no-deps nemo-toolkit==2.5.2
COPY containers/tts-kani/requirements.lock /tmp/requirements.lock
RUN pip install -r /tmp/requirements.lock

FROM base
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libsndfile1 && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/venv /opt/venv
COPY --from=src /src /app/kani/repo
COPY tts-vieneu/kani/serve.py tts-vieneu/kani/stubs.py /app/kani/
ENV PATH=/opt/venv/bin:$PATH PYTHONPATH=/app/kani PORT=8605 NT=8 KANI_FP32=1 PYTHONWARNINGS=ignore
RUN useradd -u 1000 -m -d /home/app app && mkdir -p /models /app/stt /app/hub /app/wyoming && chown -R app:app /models /app
USER app
WORKDIR /app/kani
# Model KHÔNG nằm trong image (volume `models`). BAKE_MODELS=1 tải sẵn vào /models trong image
# (volume mới tạo sẽ được khởi tạo từ nội dung này).
ARG BAKE_MODELS=0
RUN if [ "$BAKE_MODELS" = 1 ]; then python /app/common/prefetch.py tts-kani; fi
EXPOSE 8605
CMD ["python", "/app/common/entry.py", "/app/kani/serve.py"]
