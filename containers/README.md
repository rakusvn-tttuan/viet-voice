# viet-voice - container CPU

Mỗi engine một image CPU, gateway một image, `compose.yaml` ghép theo profile. Model **không** nằm trong image: dùng volume `models`
(`HF_HOME=/models/hf`); muốn đóng sẵn thì `--build-arg BAKE_MODELS=1`.

**Trạng thái kiểm thử (30-11-2026):** chưa có image nào build xong (máy dev bị SSL inspection nên `pip` trong container lỗi chứng chỉ). Đã kiểm `docker build --check`
và `docker compose config`; bảng dung lượng/RAM dưới đây là **ước tính**, chưa đo. Máy dev sau SSL inspection: xem `local-ca/` (cách tạm, không commit).

## Bảng image

| service (image `viet-voice/<service>:cpu`) | cổng | base | model (tải lần đầu) | image ước tính* | RAM ước tính** | profile |
|---|---|---|---|---|---|---|
| gateway | 8700 | python 3.12 | silero VAD 2 MB | ~0,5 GB | 0,3-0,6 GB | lite, quality, full |
| wyoming-zip (image upstream, ghim digest) | nội bộ 10300 | image upstream (565 MB) | zipformer 30 MB + NghiTTS 3 giọng ~180 MB | ~0,57 GB | 0,4-0,7 GB | lite, quality, full |
| tts-nghitts (proxy -> wyoming-zip) | 8604 | python 3.12 | không (model ở wyoming-zip) | ~0,2 GB | <0,1 GB | lite, quality, full |
| stt-onnx (gipformer, gipformer-int8, vietasr) | 8611 | python 3.12 | ~0,1 GB + viet-asr | ~0,5 GB | 0,4-1,0 GB | lite, quality, full |
| tts-vieneu (VieNeu v3 Turbo, ONNX) | 8601 | python 3.12 | ~0,77 GB | ~1,2 GB (gradio nằm trong uv.lock) | 1,4 GB | quality, full |
| stt-torch (phowhisper-*, phoasr, chunkformer) | 8612 | python 3.12 + torch CPU | ~1,3 GB (tiny/base/small + phoasr + chunkformer) | ~2,5 GB | 0,5-2 GB tuỳ engine | quality, full |
| tts-vietvoice | 8602 | python 3.11 + torch CPU | 1,44 GB | ~1,8 GB | 4,4 GB | full |
| tts-viettts (CC-BY-NC) | 8603 | python 3.10 + torch 2.0.1 CPU | 2,2 GB | ~1,6 GB | 4,2 GB | full |
| tts-kani | 8605 | python 3.12 + torch CPU + NeMo | 0,7 GB + codec | ~3 GB | 2,8 GB | full |
| stt-wyoming (proxy -> wyoming-zip/gip) | 8613 | python 3.12 | không | ~0,2 GB | <0,1 GB | full |
| wyoming-gip (image upstream, ghim digest) | nội bộ 10300 | image upstream | gipformer ~80 MB + ZeroTTS ~0,5 GB | ~0,57 GB | 0,7-1,0 GB | full |

\* chưa đo, suy từ gói đã ghim (`requirements.lock`) và base `python:3.x-slim` 188 MB. \*\* RAM đỉnh lấy từ số đo của từng demo trên máy dev.
Cổng host bind `127.0.0.1`; đổi bằng `VV_PORT_GATEWAY`, `VV_PORT_NGHITTS`, `VV_PORT_STT_ONNX`, `VV_PORT_VIENEU`, `VV_PORT_STT_TORCH`, `VV_PORT_VIETVOICE`,
`VV_PORT_VIETTTS`, `VV_PORT_KANI`, `VV_PORT_STT_WYOMING`. Cổng Wyoming 10300 chỉ có trong mạng compose (không publish, tránh đụng container `wyoming-a`).

## Profile

| profile | service |
|---|---|
| `lite` | gateway, wyoming-zip, tts-nghitts, stt-onnx |
| `quality` | lite + tts-vieneu, stt-torch |
| `full` | quality + tts-vietvoice, tts-viettts, tts-kani, wyoming-gip, stt-wyoming |

Gateway đọc `containers/engines.compose.yaml` (mount vào `/srv/vv/engines.yaml`, biến `VV_ENGINES` và `VV_ENGINES_FILE`): url theo tên service, `start/stop: null`
(compose quản lý container, không dùng supervisor), `llm.base_url` trỏ `host.docker.internal:11435` (Ollama `ollama-bench` trên host).
Sinh lại khi `engines.yaml` đổi: `bash containers/gen-engines-compose.sh`.

## Build và chạy

Chạy từ thư mục `containers/` (context build là gốc repo; mỗi Dockerfile có `Dockerfile.dockerignore` chỉ cho phép đúng file cần).

```bash
cd /f/tmp/viet-voice/containers
docker compose --profile lite    up -d --build      # gateway + nghitts + stt-onnx
docker compose --profile quality up -d --build
docker compose --profile full    up -d --build
docker compose --profile lite ps                    # cột health theo /health
curl -s http://127.0.0.1:8700/health
docker compose --profile full down                  # dừng (volume giữ nguyên; thêm -v để xoá model đã tải)
```
Build riêng một image (từ gốc repo):
```bash
docker build -f containers/stt-onnx/Dockerfile -t viet-voice/stt-onnx:cpu .
docker build -f containers/stt-onnx/Dockerfile -t viet-voice/stt-onnx:cpu --build-arg BAKE_MODELS=1 .   # đóng sẵn model
```
Upstream được clone đúng commit trong `upstream.tsv` (ARG `REPO_URL`, `REPO_COMMIT` đầu mỗi Dockerfile; sửa tay nếu `upstream.tsv` đổi). Base image ghim theo digest.
Luồng CPU: `VV_THREADS` (mặc định 8). `VV_COMMERCIAL=1` làm gateway từ chối engine license NC (viet-tts).

## Mạng thường vs. máy dev sau SSL inspection

Dockerfile và `compose.yaml` không có bước CA: build thẳng trên mạng bình thường (`docker compose --profile lite up -d --build`).
Máy dev bị SSL inspection (lỗi `self-signed certificate in certificate chain`) dùng `containers/local-ca/` (nằm trong `.gitignore`, xem `local-ca/README.md`).

## Tải model trước

- Chạy một lần: `docker compose --profile full up -d` rồi chờ healthy (model tải vào volume ở lần chạy đầu: viettts/vietvoice/vieneu/kani nạp lúc khởi động; `stt-*` nạp lười ở request đầu của từng engine).
- Tải trước không cần chạy server (ví dụ ngay sau build):
  ```bash
  docker compose --profile quality run --rm --no-deps stt-onnx python /app/common/prefetch.py stt-onnx
  docker compose --profile quality run --rm --no-deps stt-torch python /app/common/prefetch.py stt-torch
  docker compose --profile quality run --rm --no-deps tts-vieneu python /app/common/prefetch.py tts-vieneu
  ```
  (`prefetch.py` nhận `stt-onnx|stt-torch|tts-vieneu|tts-vietvoice|tts-viettts|tts-kani`.)
- Đóng sẵn vào image: `BAKE_MODELS=1 docker compose --profile quality build`. Volume `models` mới tạo sẽ được khởi tạo từ nội dung baked.
- Dùng lại model đã tải trên Windows (không cần mạng trong container), ví dụ cache HF của demo:
  ```bash
  docker run --rm -v viet-voice_models:/models -v F:/tmp/viet-voice/.hf-cache:/src:ro alpine sh -c 'mkdir -p /models/hf && cp -a /src/. /models/hf/ && chown -R 1000:1000 /models'
  # model upstream Wyoming (đã có từ wyoming/prefetch.py):
  docker run --rm -v viet-voice_wy-zip-cache:/c -v viet-voice_wy-zip-models:/m -v F:/tmp/viet-voice/wyoming/data:/d:ro alpine sh -c 'cp -a /d/a-cache/. /c/ && cp -a /d/a-models/. /m/ && chown -R 1000:1000 /c /m'
  ```
  (volume có tiền tố `viet-voice_` vì `name: viet-voice` trong compose.)

## Thiết kế ngắn

- `containers/common/entry.py` chạy nguyên script worker đã có (`hub/stt_serve.py`, `wyoming/serve.py`, `tts-*/serve.py`) mà không sửa chúng: ép bind `0.0.0.0` và đổi đích Wyoming
  (`WYOMING_MAP`) sang tên service compose. `tts-vieneu` dùng thẳng `apps.openai_speech` của upstream (`HOST=0.0.0.0`; upstream chỉ cảnh báo vì không đặt `VIENEU_API_KEY`, cổng chỉ bind `127.0.0.1` ở host).
- `requirements.lock` mỗi service sinh từ venv đã chạy được trên máy dev (bỏ gói Windows và torch); PyTorch cài riêng từ `https://download.pytorch.org/whl/cpu`.
  `tts-viettts/cpu.patch` là 2 chỗ sửa CPU của viet-tts (bỏ `.half()` khi không có CUDA, `.clone()` trong `fade_in_out_audio`); `tts-kani` cài `nemo-toolkit --no-deps` và dùng `stubs.py`.
- Chạy với user `app` (uid 1000); `/models` thuộc `app` để volume mới ghi được.

## Vấn đề đã gặp

- Trên máy dev sau SSL inspection, build `stt-onnx` và `tts-nghitts` dừng ở `pip install`: `SSLCertVerificationError ... self-signed certificate in certificate chain`
  khi lấy `https://pypi.org/simple/...`. Đây là lý do có `local-ca/`; Dockerfile chuẩn không bị ảnh hưởng ở mạng thường.
- Đã kiểm: `docker build --check` sạch cho cả 9 Dockerfile; `docker compose config` hợp lệ cho 3 profile; `entry.py` (bind + đổi đích Wyoming) chạy đúng trên host.
- Chưa kiểm: `uv sync --frozen` của VieNeu, `pip install` các lock, `git apply cpu.patch`, `viet-asr` có wheel Linux hay không, torch `2.15.0+cpu` trên Linux, chạy thật từng worker,
  `/health` của gateway.
