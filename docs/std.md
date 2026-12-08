# viet-voice std — hợp đồng chung (v0.1)

Quyết định đã chốt (30-11-2026): gateway **Python FastAPI**; realtime gồm **nhận dạng trực tiếp + voice agent, chuyển qua lại trong cùng phiên**; **CPU trước**; repo **private**.

```
client (UI hub, OpenAI SDK, Home Assistant, Claude/MCP, hook)
        │  OpenAI-compatible HTTP + SSE · WS /v1/realtime · MCP (stdio)
        ▼
gateway/ (FastAPI, :8700) ── routing · queue · cache · textnorm · chunking · VAD · voices · supervisor · events
        │  std (HTTP nội bộ, bên dưới)
        ▼
engine workers (mỗi engine 1 tiến trình/container): tts-vieneu :8601 · tts-vietvoice :8602 · tts-viettts :8603
  · tts-nghitts :8604 · tts-kani :8605 · stt-onnx :8611 · stt-torch :8612 · stt-wyoming :8613
LLM (voice agent): OpenAI-compatible chat, mặc định Ollama http://127.0.0.1:11435/v1 model qwen3-asmcmp:latest = Qwen3-0.6B Q8_0 (container ollama-bench)
```

## 1. Registry: `engines.yaml` (gốc repo)
Nguồn sự thật duy nhất về engine (thay `hub/providers.json`). Mỗi mục là một **manifest**:

```yaml
- id: nghitts                 # duy nhất, dùng làm `model` trong API
  kind: tts                   # tts | stt
  name: NghiTTS (wyoming, sherpa-onnx)
  url: http://127.0.0.1:8604  # gốc std của worker
  engine: null                # STT: tên engine truyền cho worker (?engine=)
  sample_rate: 22050
  stream: sentence            # none | sentence | native  (native = worker tự stream, vd VieNeu)
  realtime: true              # rtf_cpu < 1 → được dùng cho realtime/agent
  rtf_cpu: 0.4                # số đo gần nhất trên máy dev (CPU)
  clone: false                # hỗ trợ POST /v1/voices
  voices: dynamic             # dynamic (GET /v1/voices) | danh sách cố định
  license: MIT                # SPDX; chứa "NC" → bị chặn khi VV_COMMERCIAL=1
  start: hub/start-wyoming-tts.sh   # lệnh khởi động (bash, cwd = gốc repo); null = không quản lý
  stop: null                  # lệnh dừng thêm (vd docker stop …)
  container: tts-nghitts      # tên service trong containers/compose.yaml
  tags: [fast, default-tts]   # alias: tts-fast, tts-quality, stt-fast, stt-accurate
```
Alias model: `tts-fast` → engine `realtime: true` có `rtf_cpu` nhỏ nhất đang online; `tts-quality`, `stt-fast`, `stt-accurate` theo `tags`.

## 2. std — giao diện worker (gateway gọi vào)
TTS worker:
| Route | Mô tả |
|---|---|
| `GET /health` | 200 khi đã nạp model |
| `GET /v1/voices` | một trong các dạng: `["a","b"]` · `{"voices":[…],"default":…}` · `{"data":[{"id","name","description"}]}` (gateway chuẩn hoá thành `[{id,label}]`) |
| `POST /v1/audio/speech` | JSON `{input, voice?, response_format:"wav"\|"pcm", speed?, stream_format?}` → `audio/wav` (hoặc PCM s16le mono khi `pcm`). Worker `stream: native` hỗ trợ `stream_format:"audio"` (body chunked). |
| `POST /v1/voices` *(tuỳ chọn, `clone: true`)* | multipart `name`, `file` (wav 3–10 s) → `{id}` |

STT worker (`hub/stt_serve.py` là bản mẫu):
| Route | Mô tả |
|---|---|
| `GET /health` | `{"engines":[…],"loaded":[…]}` |
| `POST /transcribe?engine=<id>` | body WAV (PCM16/float32, mọi sample rate) → `{text, ms, audio_s, load_ms}` |

## 3. API công khai của gateway (OpenAI-compatible)
| Route | Ghi chú |
|---|---|
| `GET /v1/models` | engine + alias, kèm manifest trong `metadata` |
| `POST /v1/audio/speech` | `{model, input, voice?, response_format: wav\|pcm, speed?, stream_format?: "audio"\|"sse", normalize?: true, async?: false}`. `async: true` → `202 {id, status: "queued", url, output_url}`, kết quả lấy ở `/v1/history/{id}`. Không có `stream_format` → trả nguyên file. `"audio"` → chunked body (wav header độ dài 0xFFFFFFFF rồi PCM; hoặc PCM thô khi `pcm`). `"sse"` → `event: speech.segments` `{"type":"speech.segments","total","segments":[câu đã chuẩn hoá…]}` (kế hoạch hàng đợi đoạn), `speech.segment` `{"type":"speech.segment","index","total","state":"running"|"done", (done:) "cached","ms","audio_s","engine"}`, `speech.audio.delta` `{"type":"speech.audio.delta","audio":"<base64 pcm s16le>","segment":<index đoạn>,…}` … `speech.audio.done` `{"type":"speech.audio.done","usage":{…}}`. Chế độ `async`: `/v1/history/{id}` có `meta.progress {total, done, current}` khi đang chạy. Header `X-Sample-Rate`. |
| `POST /v1/audio/transcriptions` | multipart `file`, `model`, `language?`, `response_format: json\|text\|verbose_json`, `stream?: true` → SSE `transcript.text.delta` `{delta}` … `transcript.text.done` `{text}` (stream theo đoạn VAD với audio dài). `async=true` → 202 như speech. |
| `GET /v1/voices?model=` · `POST /v1/voices` · `DELETE /v1/voices/{id}` | thư viện giọng; giọng clone lưu trong `voices/` (wav mẫu + `voices.json`: id, engine, tên, người đồng ý, ngày, license) |
| `GET /v1/history?kind=&status=&q=&before=&limit=` · `GET /v1/history/{id}` · `GET /v1/history/{id}/input\|output[?download=true]` · `POST /v1/history/{id}/cancel` · `DELETE /v1/history/{id}` | lịch sử chuyển đổi (mục 5a) |
| `GET /v1/audit?action=&before=&limit=` | nhật ký thao tác (mục 5a) |
| `GET /v1/settings` · `PUT /v1/settings` · `POST /v1/settings/llm/test` | cài đặt LLM (mục 5b); cần mã quản trị khi đặt `VV_ADMIN_TOKEN` |
| `WS /v1/realtime` | mục 4 |
| `GET /health` · `GET /v1/engines` · `POST /v1/engines/{id}/start\|stop` · `GET /events` (SSE) | quản trị + realtime dashboard (port từ `hub/server.mjs`). `{id}`: id engine, tên worker STT, tên service container, `all`, `llm`. Chế độ container: start/stop container (mục 6). `VV_ADMIN_TOKEN` đặt → start/stop cần `Authorization: Bearer <token>` hoặc `X-Admin-Token`. |
| `GET /` | UI (`ui/`) |

Lỗi theo dạng OpenAI: `{"error":{"message","type","code"}}`.

## 4. `WS /v1/realtime` — tập con OpenAI Realtime
Âm thanh vào/ra: PCM s16le mono base64. Mặc định vào 16 kHz (`input_audio_format: "pcm16"`, `input_sample_rate`), ra theo engine TTS (báo trong `session.updated`).

Client → server:
- `session.update` `{session: {mode: "transcription"|"agent", stt_model, tts_model, voice, instructions, llm_model, vad: {threshold, silence_ms, prefix_ms}, input_sample_rate}}` — **đổi `mode` bất kỳ lúc nào**, áp dụng cho lượt nói kế tiếp.
- `input_audio_buffer.append` `{audio}` · `input_audio_buffer.commit` · `input_audio_buffer.clear`
- `response.cancel` (barge-in: ngắt câu trả lời đang phát)

Server → client:
- `session.created` / `session.updated` `{session}`
- `input_audio_buffer.speech_started` / `speech_stopped` `{audio_start_ms|audio_end_ms}`
- `conversation.item.input_audio_transcription.delta` `{item_id, delta}` (partial: nhận dạng lại cửa sổ đang nói mỗi ~1 s)
- `conversation.item.input_audio_transcription.completed` `{item_id, transcript, stt_ms}`
- *(mode agent)* `response.created` → `response.text.delta` `{delta}` → `response.audio.delta` `{audio, sample_rate}` (từng câu, ngay khi LLM xong câu đó) → `response.audio_transcript.done` → `response.done` `{usage: {llm_ms, ttfb_ms, tts_ms}}`
- `error` `{error:{message,code}}`

VAD: Silero VAD (ONNX, chạy CPU); không tải được thì rơi về VAD năng lượng. Người dùng nói chen khi agent đang trả lời → tự `response.cancel`.

## 5. Xử lý dùng chung (gateway)
- `textnorm` (vi): số nguyên/thập phân (dấu phẩy thập phân, dấu chấm hàng nghìn), %, tiền (đồng, USD), ngày `dd/mm/yyyy`, giờ `hh:mm`, viết tắt (`TP.HCM`, `VN`, …), từ tiếng Anh thường gặp (từ điển `textnorm/lexicon.tsv`), ký hiệu. Bật mặc định cho TTS (`normalize: false` để tắt).
- `chunking`: tách câu (không cắt ở số thập phân, viết tắt), gộp câu ngắn, cắt câu > `max_chars` (mặc định 200) ở dấu phẩy/khoảng trắng.
- STT hậu xử lý: chữ thường → viết hoa đầu câu; tuỳ chọn thêm dấu câu bằng LLM (`postprocess: "llm"`).
- Chuẩn hoá âm lượng vào STT (peak 0.7), resample về 16 kHz.
- Cache TTS: `sha256(engine, voice, speed, normalized_text)` → `.cache/tts/<hash>.wav`.
- Hàng đợi: mỗi engine 1 semaphore (CPU: 1 job), ưu tiên realtime > HTTP > batch.
- Định tuyến dự phòng: engine yêu cầu offline/lỗi → engine cùng loại `realtime` nhanh nhất (header `X-Engine` cho biết engine thực chạy).
- `VV_COMMERCIAL=1` → từ chối engine có license chứa `NC`.

## 5a. Lịch sử, nhật ký thao tác, timeout Cloudflare
- **Lịch sử chuyển đổi** (`app/history.py`): mỗi lượt `POST /v1/audio/speech` / `/v1/audio/transcriptions` (mọi chế độ: thường, async, SSE, stream audio) thành một bản ghi trong `VV_DATA/viet-voice.db` (mặc định `<repo>/data`, container: volume `gw-data`): `id, ts, kind, status (queued|running|done|error|cancelled), mode, model, engine, voice, input_text, output_text, audio_s, ms, error, client`. File lưu ở `VV_DATA/files/YYYY-MM-DD/<id>/` (`input.txt|input.<đuôi gốc>`, `output.wav|output.txt`; stream bị ngắt giữa chừng vẫn lưu phần đã có). Response có header `X-History-Id` (SSE: `history_id` trong sự kiện `done`). Realtime (`WS`) không ghi lịch sử.
- **Nhật ký thao tác** (`app/audit.py`, middleware ASGI): mọi request POST/PUT/PATCH/DELETE và phiên WS → bảng `audit`: lúc, IP client (`CF-Connecting-IP` → `X-Forwarded-For` → địa chỉ kết nối), user-agent, method, path, `action` (`tts`, `stt`, `engine.start|stop`, `voice.create|delete`, `history.cancel|delete`, `realtime`), mã HTTP, thời gian, `ref` (id lịch sử), `detail`. GET không ghi.
- Biến môi trường: `VV_DATA`, `VV_HISTORY=0` (tắt lịch sử; nhật ký vẫn ghi; `async` bị từ chối), `VV_HISTORY_DAYS` (mặc định 30, `0` = giữ mãi; nhật ký giữ gấp 3), `VV_KEEPALIVE_S` (mặc định 15).
- **Timeout Cloudflare** (tunnel/proxy cắt khi origin im lặng ~100 s → 524): UI dùng `async=true` rồi hỏi `/v1/history/{id}`, không request nào giữ kết nối lâu. Với client gọi đồng bộ: SSE (speech/transcriptions) gửi comment `: ka` mỗi `VV_KEEPALIVE_S` giây kể cả trước chunk đầu (lỗi sau khi đã mở stream trả bằng `event: error`); transcriptions `json|verbose_json` chạy quá `VV_KEEPALIVE_S` thì trả 200 và đệm khoảng trắng đầu body tới khi có JSON (lỗi lúc đó nằm trong body `{"error":…}`, mã vẫn 200). `POST /v1/audio/speech` không stream và `response_format=text` không có keepalive: qua Cloudflare với văn bản dài hãy dùng `async=true` hoặc `stream_format`.

## 5b. LLM: OpenAI-compatible hoặc Anthropic (Claude)
`app/settings.py`, lưu ở `VV_DATA/settings.json` (quyền 600), sửa ở tab **Cài đặt** của UI. Khoá/token không bao giờ trả ra API (chỉ 4 ký tự cuối + nguồn) và không ghi vào nhật ký thao tác (chỉ tên trường).
- `provider: openai` — server tương thích OpenAI (`/chat/completions` stream). `base_url`, `model` trống = theo `engines.yaml` `llm:`. `api_key` (API key hoặc access token, gửi `Authorization: Bearer`) trống = `VV_LLM_API_KEY`.
- `provider: anthropic` — Claude qua Messages API (SDK `anthropic`, stream). `model` mặc định `claude-opus-5-5`; `auth: api_key | access_token`: `api_key` (trống = `ANTHROPIC_API_KEY`) hoặc `auth_token` = access token OAuth gửi `Authorization: Bearer` (trống = `ANTHROPIC_AUTH_TOKEN`); access token thường hết hạn sau vài giờ. `effort` mặc định `low` (voice agent cần trả lời nhanh), `max_tokens` tối thiểu 2048 vì thinking tính vào đó. `fallbacks: true` (mặc định) bật server-side fallback (`server-side-fallback-2026-07-01`, `fallbacks: "default"`) cho model hỗ trợ khi Claude từ chối trả lời.
- `system` trống = theo `engines.yaml`. `llm_model` của phiên realtime đè `model` của provider đang chọn.
- `GET /v1/engines` → `llm: {provider, model, base_url, online}`; anthropic `online` = đã có khoá/token (không gọi API mỗi nhịp), openai kiểm `GET {base_url}/models`, cache 30 s.

## 6. Container
`containers/`: mỗi engine 1 Dockerfile (CPU), `gateway.Dockerfile`, `compose.yaml` với profile `lite` (gateway + nghitts + stt-onnx), `quality` (+ vieneu + stt-torch), `full` (+ vietvoice, viettts, kani, wyoming STT). Model nằm trong volume `models` (không đóng vào image; `--build-arg BAKE_MODELS=1` để đóng). CA công ty truyền bằng `--secret id=ca,src=<pem>` + `update-ca-certificates` — **không bao giờ tắt kiểm tra TLS**.

**Bật/tắt container từ UI** (`app/containers.py`): gateway có `VV_DOCKER_URL=http://docker-proxy:2375` thì `POST /v1/engines/{id}/start|stop` start/stop container compose của engine (trường `container` trong `engines.compose.yaml`), bật trước các service nó phụ thuộc (nhãn `com.docker.compose.depends_on`, không chờ healthy); stop chỉ dừng đúng container đó. Chỉ điều khiển container thuộc project `VV_COMPOSE_PROJECT` (mặc định `viet-voice`) mà engine trỏ tới + phụ thuộc của chúng, không bao giờ `gateway`/`docker-proxy`. `docker-proxy` (tecnativa/docker-socket-proxy) chỉ mở `CONTAINERS` (đọc) + `ALLOW_START`/`ALLOW_STOP`, nằm trên network nội bộ `dockerctl` chỉ gateway thấy. Container chưa tạo (profile chưa `up`) hiện "chưa tạo container": tạo bằng `docker compose --profile full up -d <service>`. `GET /v1/engines` có thêm `containers: {enabled, error, services}` và `tts[].container`, `workers[<worker>].container`.

## 7. MCP
`mcp/server.py` (stdio, SDK `mcp`): tools `speak(text, voice?, model?, play?)`, `transcribe(path, model?)`, `list_voices(model?)`, `list_engines()`, `clone_voice(name, path, consent)` — gọi gateway qua HTTP (`VV_GATEWAY`, mặc định `http://127.0.0.1:8700`).
