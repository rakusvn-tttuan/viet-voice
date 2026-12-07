# viet-voice — TTS/STT tiếng Việt chạy local trên CPU

Bộ công cụ giọng nói tiếng Việt chạy hoàn toàn trên máy (không cần GPU, không gọi dịch vụ đám mây): nhiều engine
đọc (TTS) và nghe (STT) mã nguồn mở được gom sau **một gateway tương thích OpenAI**, có voice agent realtime qua
WebSocket, UI web, MCP server cho Claude Code và bộ container Docker.

> Trạng thái: dự án thử nghiệm, phát triển và đo trên Windows 11 (i5-1340P, 16 luồng, không GPU NVIDIA).
> Kiểm tra license từng model trước khi dùng thương mại (xem bảng engine).

## Tính năng

**Gateway** (`gateway/`, FastAPI, `127.0.0.1:8700`)
- API **tương thích OpenAI**: `POST /v1/audio/speech`, `POST /v1/audio/transcriptions`, `GET /v1/models`, `/v1/voices`
  → dùng được ngay với OpenAI SDK (`base_url="http://127.0.0.1:8700/v1"`).
- **Định tuyến + dự phòng**: alias `tts-fast`, `tts-quality`, `tts-batch`, `stt-fast`, `stt-accurate` (và `tts-1`, `tts-1-hd`,
  `whisper-1`); engine lỗi/tắt → tự chuyển sang engine cùng loại nhanh nhất đang chạy, header `X-Engine` báo engine thực chạy.
- **Stream TTS**: trả cả file, chunked audio, hoặc SSE theo từng câu (audio đầu tiên sau ~0,5 s với NghiTTS).
- **Chuẩn hoá văn bản tiếng Việt**: số, số thập phân `12,5`, %, tiền, ngày giờ, số điện thoại, viết tắt, từ tiếng Anh
  (từ điển `lexicon.tsv`); tách câu thông minh (không cắt số thập phân, `TP.`…).
- **Cache TTS** theo câu, **hàng đợi ưu tiên** mỗi worker (realtime > HTTP > batch), huỷ request khi client ngắt.
- **STT**: chuẩn hoá âm lượng, resample 16 kHz, cắt audio dài theo VAD và stream kết quả (SSE), tuỳ chọn thêm dấu câu bằng LLM.
- **Thư viện giọng clone** (engine hỗ trợ clone, bắt buộc có xác nhận đồng ý của chủ giọng).
- **Supervisor**: bật/tắt tiến trình worker theo `engines.yaml`; giám sát realtime qua `GET /events` (SSE) và UI.
- `VV_COMMERCIAL=1` chặn các engine có license phi thương mại.

**Realtime** — `WS /v1/realtime` (tập con giao thức OpenAI Realtime)
- Một phiên vừa **nhận dạng trực tiếp** (chữ tạm mỗi ~1 s, chữ chốt khi ngừng nói) vừa làm **voice agent**
  (STT → LLM local → TTS từng câu), chuyển chế độ ngay trong phiên; Silero VAD, ngắt lời (barge-in).

**Client**
- UI web `ui/` (gateway phục vụ tại `/` và `/realtime.html`): thử TTS/STT, nghe mẫu, so sánh engine, giám sát.
- MCP server `mcp/` (stdio) cho Claude Code / agent khác: `speak`, `transcribe`, `list_voices`, `list_engines`, `clone_voice`.
- Container `containers/`: mỗi engine một image CPU, `compose.yaml` với profile `lite` / `quality` / `full`.

## Kiến trúc

```
 client: UI web · OpenAI SDK · Home Assistant · Claude Code (MCP) · hook
              │  HTTP OpenAI-compatible + SSE · WS /v1/realtime · MCP stdio (mcp/server.py)
              ▼
 ┌─────────────────────── gateway/ (FastAPI :8700) ───────────────────────┐
 │ api_openai · realtime (VAD, session, agent) · admin (supervisor, /events)│
 │ services: routing/fallback · priority queue · TTS cache · textnorm ·     │
 │           chunking · STT post-process · LLM stream      ← engines.yaml   │
 └──────────────┬───────────────────────────────┬──────────────────────────┘
                │  "std" HTTP nội bộ            │ OpenAI chat
                ▼                               ▼
 TTS workers  :8601 vieneu · :8602 vietvoice    LLM: Ollama :11435
              :8603 viet-tts · :8604 nghitts    (Qwen3-0.6B)
              :8605 kani
 STT workers  :8611 onnx (gipformer, vietasr) · :8612 torch (phowhisper, phoasr, chunkformer)
              :8613 wyoming (zipformer/gipformer qua Wyoming :10300/10301, Docker)
```

- **`engines.yaml`** là nguồn sự thật duy nhất về engine (URL, loại, RTF, license, stream, lệnh start/stop, tags → alias);
  gateway tự đọc lại khi file đổi.
- Mỗi engine là một **worker** HTTP mỏng bọc repo gốc (clone đúng commit theo `upstream.tsv`), cùng giao diện
  `GET /health`, `POST /v1/audio/speech` (TTS) hoặc `POST /transcribe?engine=` (STT).
- Hợp đồng chi tiết: [`docs/std.md`](docs/std.md); bố cục module gateway: [`docs/gateway-internals.md`](docs/gateway-internals.md);
  giao thức realtime: [`gateway/README_realtime.md`](gateway/README_realtime.md); sơ đồ: [`docs/architecture.html`](docs/architecture.html).

## Engine

RTF = thời gian xử lý / độ dài audio, đo trên CPU máy dev (thường đang bận, nên là số bi quan). RTF < 1 mới dùng được realtime.

| id | Loại | Engine | Cổng | RTF CPU | Realtime | License |
|---|---|---|---|---|---|---|
| `nghitts` | TTS | NghiTTS (Wyoming, sherpa-onnx) — mặc định | 8604 | 0,4 | ✓ | MIT |
| `vieneu` | TTS | VieNeu-TTS v3 Turbo (ONNX, clone giọng) | 8601 | 1,3 | – | Apache-2.0 |
| `vietvoice` | TTS | VietVoice-TTS | 8602 | 8,9 | – | MIT |
| `viet-tts` | TTS | viet-tts (dangvansam) | 8603 | 6,1 | – | **CC-BY-NC-4.0** (model) |
| `kani` | TTS | kani-tts-370m-vie | 8605 | 8,5 | – | Apache-2.0 |
| `gipformer` / `-int8` | STT | Gipformer 1.5 (sherpa-onnx) — mặc định | 8611 | 0,1–0,2 | ✓ | Apache-2.0 |
| `vietasr` | STT | viet-asr | 8611 | 0,2 | ✓ | Apache-2.0 |
| `phowhisper-tiny/base/small` | STT | PhoWhisper | 8612 | 0,2 / 0,4 / 1,0 | ✓ / ✓ / – | BSD-3-Clause |
| `phoasr` | STT | PhoASR (whisper-small) | 8612 | 1,0 | – | xem upstream |
| `chunkformer` | STT | ChunkFormer | 8612 | 0,3 | ✓ | xem upstream |
| `wyoming-zipformer/gipformer` | STT | Zipformer / Gipformer qua Wyoming | 8613 | 0,25 | ✓ | Apache-2.0 |

WER trên 15 câu FLEURS vi_vn (`stt/results/`): gipformer 4,1 %, gipformer-int8 5,0 %, chunkformer 6,4 %, phoasr 7,5 %,
phowhisper-small 9,9 %, phowhisper-base 10,2 %, phowhisper-tiny 15,8 %. Số đo chi tiết và lỗi đã gặp: README trong thư mục từng engine.

## Cấu trúc thư mục

| Thư mục | Nội dung |
|---|---|
| `gateway/` | gateway FastAPI (uv project, Python 3.12) + test |
| `ui/` | UI web do gateway phục vụ (`index.html`, `realtime.html`) |
| `mcp/` | MCP server stdio gọi gateway |
| `containers/` | Dockerfile CPU từng engine, `compose.yaml`, `engines.compose.yaml` |
| `tts-vieneu/`, `tts-vietvoice/`, `wyoming/` | worker + script cài/bench của từng engine TTS (và Wyoming STT) |
| `stt/`, `workers/stt_serve.py` | engine STT, bench, worker STT dùng chung |
| `stt-testset/` | danh sách 15 câu FLEURS (`refs.tsv`); wav tạo lại bằng `pick.py` |
| `hub/` | trang demo cũ (Node, :8600), giữ lại để tham khảo; vài script start vẫn dùng |
| `docs/` | hợp đồng API, bố cục gateway, sơ đồ kiến trúc |
| `engines.yaml`, `upstream.tsv` | registry engine; repo gốc + commit ghim |

Không có trong git (tạo lại khi cài): repo gốc của engine (`**/repo/`, `stt/gipformer`…), venv, model, cache, file wav/log.

## Bắt đầu nhanh

Cần `git`, [`uv`](https://docs.astral.sh/uv/) ≥ 0.12, Docker (cho Wyoming/NghiTTS), ~25 GB đĩa. Hướng dẫn đầy đủ: [`INSTALL.md`](INSTALL.md).

```bash
export UV_CACHE_DIR=$PWD/.uv-cache HF_HOME=$PWD/.hf-cache TORCH_HOME=$PWD/.torch-cache PYTHONUTF8=1
./setup-upstream.sh                                   # clone repo gốc các engine đúng commit

cd gateway && uv sync --python 3.12
uv run pytest -q                                      # test không cần engine (worker giả)
uv run uvicorn app.main:app --host 127.0.0.1 --port 8700
# UI: http://127.0.0.1:8700/   ·   realtime: http://127.0.0.1:8700/realtime.html
```

Tối thiểu cho realtime trên CPU: **NghiTTS** (`wyoming/`, `docker compose up -d`) + **STT onnx** (`stt/venv-onnx`) — xem `INSTALL.md` mục 4.
Hoặc chạy bằng container: `cd containers && docker compose --profile lite up -d --build`.

```bash
curl -s localhost:8700/v1/audio/speech -H 'content-type: application/json' \
  --data-binary '{"model":"tts-fast","input":"Xin chào, đây là thử nghiệm."}' -o out.wav
curl -s localhost:8700/v1/audio/transcriptions -F model=stt-fast -F file=@out.wav
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8700/v1", api_key="không-cần")
with client.audio.speech.with_streaming_response.create(model="tts-fast", input="Chào bạn.", voice="Ngọc Huyền (mới)",
        response_format="wav") as r:
    r.stream_to_file("out.wav")
```

Thêm MCP vào Claude Code: `claude mcp add viet-voice -- uv --directory <repo>/mcp run server.py` (xem [`mcp/README.md`](mcp/README.md)).

## Hạn chế đã biết

- Chỉ chạy CPU; PyTorch luôn cài bản CPU.
- Một số script worker/bench còn ghi cứng đường dẫn `F:/tmp/viet-voice` — đặt repo ở đó hoặc thay chuỗi theo `INSTALL.md` mục 1.
- Image container chưa được build/kiểm thử đầy đủ (máy dev sau SSL inspection); dung lượng/RAM trong `containers/README.md` là ước tính.
- Không bao giờ tắt kiểm tra TLS; mạng có SSL inspection thì tải model trên host rồi mount vào container.
- Clone giọng chỉ khi chủ giọng đồng ý. Model `viet-tts` cấm thương mại.
