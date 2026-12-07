# Gateway (FastAPI, :8700). Context = gốc repo:
#   docker build -f containers/gateway.Dockerfile -t viet-voice/gateway:cpu .
# Bố cục trong image giữ nguyên bố cục repo (gateway/app/config.py suy ROOT = cha của gateway/):
#   /srv/vv/gateway  mã nguồn + .venv      /srv/vv/engines.yaml  mount từ containers/engines.compose.yaml (VV_ENGINES)
#   /srv/vv/.cache   cache TTS + silero    /srv/vv/voices        thư viện giọng clone (volume)
#   /srv/vv/data     lịch sử chuyển đổi + nhật ký thao tác (volume gw-data)
ARG PY_IMAGE=python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
FROM ${PY_IMAGE}
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1        
RUN pip install uv==0.12.5
ENV UV_PROJECT_ENVIRONMENT=/srv/vv/gateway/.venv UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never     PATH=/srv/vv/gateway/.venv/bin:$PATH
WORKDIR /srv/vv/gateway
COPY gateway/pyproject.toml gateway/uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY gateway/ ./
COPY ui/ /srv/vv/ui/
RUN uv sync --frozen --no-dev
RUN useradd -u 1000 -m -d /home/app app && mkdir -p /srv/vv/.cache /srv/vv/voices /srv/vv/data && chown -R app:app /srv/vv
ENV VV_ENGINES=/srv/vv/engines.yaml VV_ENGINES_FILE=/srv/vv/engines.yaml VV_CACHE=/srv/vv/.cache     VV_MODEL_DIR=/srv/vv/.cache/models
USER app
EXPOSE 8700
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8700"]
