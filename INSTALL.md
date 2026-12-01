# Cài viet-voice trên máy mới

Viết cho người **hoặc agent** (Claude Code/Codex) làm theo từng bước. Gói zip chỉ chứa mã nguồn, cấu hình, tài liệu và kết quả bench:
repo gốc của các engine, venv, model, cache và file wav **không có trong gói** — agent tự clone/tải theo hướng dẫn dưới đây.

> Agent: đọc hết file này, `README.md`, `docs/std.md` trước. Chạy từng bước, kiểm tra kết quả ở cuối mỗi bước rồi mới sang bước sau.
> Không tắt kiểm tra TLS (`--insecure`, `verify=False`, `trusted-host`…) trong bất kỳ trường hợp nào.

## 0. Yêu cầu
| Thứ | Ghi chú |
|---|---|
| Windows 10/11 x64 (đã chạy) hoặc Linux | script dùng Git Bash trên Windows |
| `git`, Git Bash | `C:/Program Files/Git/bin/bash.exe` |
| `uv` ≥ 0.12 | tự tải Python 3.11/3.12, không cần Python hệ thống |
| `node` ≥ 20 | chỉ cho hub cũ `hub/` và hook báo tin |
| Docker (Rancher Desktop / Docker Desktop) | cho Wyoming (NghiTTS + Zipformer), viet-tts, Ollama, và nếu chạy bằng compose |
| Đĩa trống ≈ 25 GB | model ≈ 8 GB, venv torch ≈ 3 GB, image Docker |
| RAM ≥ 16 GB | profile `lite` chỉ cần ~1–2 GB |

## 1. Giải nén đúng chỗ (quan trọng)
Một số script còn ghi cứng đường dẫn **`F:/tmp/viet-voice`** (cache model, venv):
`stt/engines.py`, `stt/transcribe.py`, `stt/bench.py`, `stt/run-bench.sh`, `tts-*/**/run-server.sh`, `tts-vietvoice/vietvoice/*.py`,
`wyoming/run-server.sh`, `gateway/app/admin.py`, `mcp/server.py`.
- Cách nhanh: giải nén vào `F:\tmp\viet-voice` (tạo ổ/thư mục tương ứng).
- Khác đường dẫn: thay chuỗi `F:/tmp/viet-voice` (và `F:\\tmp\\viet-voice`) trong các file trên bằng đường dẫn mới, rồi `grep -rn "F:/tmp/viet-voice" --include=*.py --include=*.sh .` phải trống (ngoài tài liệu).

Biến môi trường dùng cho mọi bước (cache ra khỏi ổ hệ thống):
```bash
export VV=F:/tmp/viet-voice
export UV_CACHE_DIR=$VV/.uv-cache HF_HOME=$VV/.hf-cache TORCH_HOME=$VV/.torch-cache PIP_CACHE_DIR=$VV/.pip-cache PYTHONUTF8=1
cd $VV && git init -q 2>/dev/null; git add -A >/dev/null 2>&1   # gói không kèm .git — tạo lại repo local nếu muốn
```

## 2. Clone repo gốc của các engine
```bash
./setup-upstream.sh          # 8 repo, đúng commit trong upstream.tsv → tts-*/*/repo, wyoming/repo, stt/{gipformer,viet-asr,PhoASR}
```
Kiểm tra: `ls tts-vieneu/vieneu/repo/apps/openai_speech.py stt/gipformer` có file.

## 3. Gateway (bắt buộc)
```bash
cd gateway && uv sync --python 3.12 && .venv/Scripts/python.exe -m pytest -q     # Linux: .venv/bin/python
.venv/Scripts/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8700
```
Kiểm tra: `curl http://127.0.0.1:8700/health` → `{"status":"ok",…}`; mở http://127.0.0.1:8700/ (UI) và `/realtime.html`.
Gateway bật/tắt worker theo `engines.yaml` (trường `start`, `workers`) — các bước dưới chỉ cần **cài** môi trường cho worker.

## 4. Engine — cài cái nào tuỳ nhu cầu
Tối thiểu cho realtime trên CPU: **NghiTTS (4a) + STT onnx (4b)**. Chi tiết, số đo và lỗi đã gặp: README trong thư mục từng engine.

### 4a. NghiTTS + Zipformer/Gipformer (Wyoming, Docker) — `wyoming/`
```bash
cd wyoming
uv venv --python 3.12 .venv && uv pip install --python .venv/Scripts/python.exe wyoming jiwer soundfile scipy huggingface_hub
docker compose up -d          # wyoming-a :10300 (zipformer + nghitts), wyoming-b :10301 (gipformer + zerotts)
```
Container tự tải model. Nếu mạng kiểm tra SSL làm container lỗi chứng chỉ: chạy `.venv/Scripts/python.exe prefetch.py` trên host
(tải + kiểm sha256) rồi để `OFFLINE=true` như trong `docker-compose.yaml` (xem `wyoming/README.md`). Proxy OpenAI: `bash run-server.sh` (:8604).

### 4b. STT — `stt/` (worker `hub/stt_serve.py` / `workers/stt_serve.py`)
Hai venv vì phụ thuộc xung đột (đọc import trong `stt/engines.py`):
```bash
cd stt
uv venv --python 3.11 venv-onnx
uv pip install --python venv-onnx/Scripts/python.exe sherpa-onnx soundfile numpy huggingface_hub jiwer psutil
uv pip install --python venv-onnx/Scripts/python.exe -e viet-asr        # engine vietasr (repo clone ở bước 2)
uv venv --python 3.11 venv-torch
uv pip install --python venv-torch/Scripts/python.exe torch torchaudio --index-url https://download.pytorch.org/whl/cpu
uv pip install --python venv-torch/Scripts/python.exe transformers soundfile numpy huggingface_hub jiwer psutil pydub imageio-ffmpeg chunkformer
```
- `deepspeed` không build được trên Windows — đừng cài (không cần cho CPU).
- Kiểm tra: `venv-onnx/Scripts/python.exe transcribe.py gipformer ../stt-testset/<file>.wav` in ra câu tiếng Việt.
- Bộ thử: `stt-testset/refs.tsv` có sẵn; file wav tạo lại bằng `uv run stt-testset/pick.py` (tải FLEURS vi_vn).
- Nếu `stt/README.md` đã có (agent STT viết sau), nó là nguồn chính xác hơn mục này.

### 4c. VieNeu-TTS v3 Turbo — `tts-vieneu/vieneu/` (ONNX, không torch)
```bash
cd tts-vieneu/vieneu && uv venv --python 3.12 .venv && uv pip install --python .venv/Scripts/python.exe vieneu psutil
bash run-server.sh            # :8601, model tự tải lần đầu; VIENEU_WATERMARK=0 để tắt watermark
```

### 4d. kani-tts-370m-vie — `tts-vieneu/kani/` (chậm, chỉ batch)
Cài khó trên Windows (nemo-toolkit không build): làm theo mục kani trong `tts-vieneu/README.md` (`nemo-toolkit==2.5.2 --no-deps`, phụ thuộc cài tay, `stubs.py`). Server: `bash run-server.sh` (:8605).

### 4e. VietVoice-TTS — `tts-vietvoice/vietvoice/` (chậm, chỉ batch)
```bash
cd tts-vietvoice/vietvoice && uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -e "repo[cpu]" psutil fastapi uvicorn imageio-ffmpeg
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cpu
bash run-server.sh            # :8602 (vv_patch.py thay ffmpeg, không sửa repo)
```

### 4f. viet-tts — `tts-vietvoice/viet-tts/` (Docker, model CC-BY-NC cấm thương mại)
Chỉ chạy Linux (vinorm). Làm theo `tts-vietvoice/viet-tts/README.md`: tải wheel Linux vào `linux-site/`, tải model `dangvansam/viet-tts`, áp 2 sửa CPU trong `repo/` (hoặc `git apply ../../containers/tts-viettts/cpu.patch`), rồi `bash run-server.sh` (:8603).

### 4g. LLM cho voice agent
`engines.yaml → llm`: Ollama OpenAI-compatible ở `http://127.0.0.1:11435/v1`, model `qwen3-asmcmp:latest` (= Qwen3-0.6B Q8_0).
Máy mới: chạy Ollama (native hoặc container cổng 11435), `ollama pull qwen3:0.6b` rồi sửa `llm.model` trong `engines.yaml` cho khớp tên; model lớn hơn trả lời tốt hơn nhưng chậm hơn trên CPU.

## 5. Kiểm tra đầu-cuối
```bash
cd gateway
curl -s -X POST http://127.0.0.1:8700/v1/audio/speech -H 'content-type: application/json' \
  --data-binary '{"model":"tts-fast","input":"Xin chào, đây là thử nghiệm."}' -o /tmp/t.wav
curl -s -X POST http://127.0.0.1:8700/v1/audio/transcriptions -F model=stt-fast -F file=@../stt-testset/1075070731814204468.wav
.venv/Scripts/python.exe tests/realtime_e2e.py --url ws://127.0.0.1:8700/v1/realtime --scenario transcription --file 9 --quiet
```
(Git Bash: gửi JSON tiếng Việt bằng `--data-binary @file.json`, `-d` dễ hỏng mã hoá.)

## 6. Tuỳ chọn
- **MCP cho Claude Code**: `cd mcp && uv sync` rồi `claude mcp add viet-voice -- uv --directory <VV>/mcp run server.py` (xem `mcp/README.md`).
- **Hook báo tin bằng giọng nói**: script ở `~/.agent-tools/tts-notify/` trên máy cũ (không nằm trong gói) — gọi `POST /v1/audio/speech` với `model: "tts-fast"`.
- **Docker compose**: `cd containers && docker compose --profile lite up -d --build` (xem `containers/README.md`). Dockerfile build thẳng trên mạng thường;
  máy sau proxy kiểm tra SSL dùng helper local `containers/local-ca/` (không có trong gói — tự viết theo `containers/README.md`).
- **Sơ đồ kiến trúc**: mở `docs/architecture.html`.
