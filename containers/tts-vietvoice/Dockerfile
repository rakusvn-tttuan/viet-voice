# Build (context = gốc repo):  docker build -f containers/tts-vietvoice/Dockerfile -t viet-voice/tts-vietvoice:cpu [--build-arg BAKE_MODELS=1] .
ARG PY_IMAGE=python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1
FROM ${PY_IMAGE} AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1             HF_HOME=/models/hf XDG_CACHE_HOME=/models/cache TORCH_HOME=/models/torch HF_HUB_DISABLE_TELEMETRY=1     OMP_NUM_THREADS=8
COPY containers/common/ /app/common/
# --- stage lấy mã nguồn upstream đúng commit (xem upstream.tsv); git không nằm trong image cuối
FROM base AS src
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
ARG REPO_URL=https://github.com/nguyenvulebinh/VietVoice-TTS
ARG REPO_COMMIT=d4e8a22
RUN git clone --quiet "$REPO_URL" /src && git -C /src checkout --quiet "$REPO_COMMIT" && rm -rf /src/.git

FROM base
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libsndfile1 && rm -rf /var/lib/apt/lists/*
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY containers/tts-vietvoice/requirements.lock /tmp/requirements.lock
COPY --from=src /src /opt/vietvoice-src
RUN pip install -r /tmp/requirements.lock && pip install "/opt/vietvoice-src[cpu]" && rm -rf /tmp/requirements.lock /opt/vietvoice-src
# serve.py + vv_patch.py (thay pydub bằng soundfile vì image không có ffmpeg); model tự tải vào ./cache -> volume models
COPY tts-vietvoice/vietvoice/serve.py tts-vietvoice/vietvoice/vv_patch.py /app/
ENV THREADS=8 NFE=8 PYTHONUTF8=1
RUN useradd -u 1000 -m -d /home/app app && mkdir -p /models /app/stt /app/hub /app/wyoming && chown -R app:app /models /app
RUN ln -s /models/vietvoice /app/cache && mkdir -p /models/vietvoice && chown -h app:app /app/cache /models/vietvoice
USER app
WORKDIR /app
# Model KHÔNG nằm trong image (volume `models`). BAKE_MODELS=1 tải sẵn vào /models trong image
# (volume mới tạo sẽ được khởi tạo từ nội dung này).
ARG BAKE_MODELS=0
RUN if [ "$BAKE_MODELS" = 1 ]; then python /app/common/prefetch.py tts-vietvoice; fi
EXPOSE 8602
CMD ["python", "/app/common/entry.py", "/app/serve.py"]
