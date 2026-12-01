# Build (context = gốc repo):  docker build -f containers/tts-viettts/Dockerfile -t viet-voice/tts-viettts:cpu [--build-arg BAKE_MODELS=1] .
ARG PY_IMAGE=python:3.10-slim-bookworm@sha256:5be5aaecb962a41567bc8041f1e9e3432cb085b037fe057f9a562630b2e4b370
FROM ${PY_IMAGE} AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1             HF_HOME=/models/hf XDG_CACHE_HOME=/models/cache TORCH_HOME=/models/torch HF_HUB_DISABLE_TELEMETRY=1     OMP_NUM_THREADS=8
COPY containers/common/ /app/common/
# --- stage lấy mã nguồn upstream đúng commit (xem upstream.tsv); git không nằm trong image cuối
FROM base AS src
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
ARG REPO_URL=https://github.com/dangvansam/viet-tts
ARG REPO_COMMIT=083acfc
RUN git clone --quiet "$REPO_URL" /src && git -C /src checkout --quiet "$REPO_COMMIT" && rm -rf /src/.git
COPY containers/tts-viettts/cpu.patch /tmp/cpu.patch
# 2 chỗ sửa cho CPU: bỏ .half() khi không có CUDA; .clone() trong fade_in_out_audio (lỗi inference tensor)
RUN cd /src && git init -q && git apply --whitespace=nowarn /tmp/cpu.patch && rm -rf .git

FROM base
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libsndfile1 && rm -rf /var/lib/apt/lists/*
# Bộ gói y như README (PyTorch 2.0.1 CPU + các gói đã ghim); vinorm có binary Linux
RUN pip install torch==2.0.1 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cpu
COPY containers/tts-viettts/requirements.lock /tmp/requirements.lock
RUN pip install --no-deps -r /tmp/requirements.lock && rm /tmp/requirements.lock
COPY --from=src /src /work/repo
COPY tts-vietvoice/viet-tts/serve.py /work/serve.py
COPY containers/tts-viettts/start.sh /work/start.sh
ENV PYTHONPATH=/work/repo THREADS=8 VOICE=cdteam PYTHONUTF8=1
RUN useradd -u 1000 -m -d /home/app app && mkdir -p /models /app/stt /app/hub /app/wyoming && chown -R app:app /models /app
RUN mkdir -p /work /models/viettts && chown -R app:app /work /models && ln -s /models/viettts /work/models && chmod +x /work/start.sh
USER app
WORKDIR /work
# Model KHÔNG nằm trong image (volume `models`). BAKE_MODELS=1 tải sẵn vào /models trong image
# (volume mới tạo sẽ được khởi tạo từ nội dung này).
ARG BAKE_MODELS=0
RUN if [ "$BAKE_MODELS" = 1 ]; then python /app/common/prefetch.py tts-viettts; fi
# License: code Apache-2.0 nhưng model/audio mẫu CC-BY-NC (cấm thương mại)
EXPOSE 8603
CMD ["/work/start.sh"]
