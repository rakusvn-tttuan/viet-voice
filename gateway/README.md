# viet-voice gateway

Cổng FastAPI (`127.0.0.1:8700`) đứng trước các engine TTS/STT tiếng Việt chạy CPU. Giao diện **tương thích OpenAI**
(`/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/models`, `/v1/voices`), thêm định tuyến + dự phòng, hàng đợi ưu tiên,
cache TTS, chuẩn hoá văn bản tiếng Việt, cắt câu, stream (SSE / chunked), thư viện giọng clone, giám sát realtime
và UI (`ui/`). Hợp đồng API: `docs/std.md`; bố cục module: `docs/gateway-internals.md`.

## Chạy

```bash
cd gateway
export UV_CACHE_DIR=F:/tmp/viet-voice/.uv-cache HF_HOME=F:/tmp/viet-voice/.hf-cache
uv sync --python 3.12                       # lần đầu (tạo .venv)
.venv/Scripts/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8700
# hoặc: uv run uvicorn app.main:app --host 127.0.0.1 --port 8700
```

- UI: <http://127.0.0.1:8700/> (TTS, STT, mẫu có sẵn, giám sát; link **Realtime ↗** → `/realtime.html`).
- Gateway tự bật/tắt worker (nút Bật/Tắt trong UI hoặc `POST /v1/engines/{id}/start|stop`). Tiến trình do gateway bật sẽ bị
  tắt khi gateway thoát; đặt `VV_KEEP_WORKERS=1` để giữ lại. Log worker: `gateway/logs/*.log`.
- Biến môi trường: `VV_COMMERCIAL=1` (từ chối engine có license chứa `NC`), `VV_ENGINES` (đường dẫn engines.yaml khác),
  `VV_CACHE` (thư mục cache, mặc định `.cache/` ở gốc repo), `VV_MAX_CHARS` (độ dài tối đa một đoạn TTS, mặc định 200).
- Registry: `engines.yaml` ở gốc repo, tự đọc lại khi file đổi.

## Model và alias

`model` là id engine (`nghitts`, `vieneu`, `gipformer`…) hoặc alias: `tts-fast`, `tts-quality`, `tts-batch`, `stt-fast`,
`stt-accurate` (tên OpenAI `tts-1`, `tts-1-hd`, `whisper-1` cũng được nhận). Bỏ trống `model` = engine mặc định.
Engine được chọn đang offline hoặc lỗi → gateway tự chuyển sang engine cùng loại, `realtime` và nhanh nhất đang online;
header `X-Engine` cho biết engine thực chạy.

## curl

```bash
# TTS, trả file wav (header X-Engine, X-Sample-Rate, X-Audio-Seconds, X-TTFA-Ms, X-RTF, X-Cached)
curl -s localhost:8700/v1/audio/speech -H 'content-type: application/json' \
  -d '{"model":"tts-fast","input":"Hôm nay VN-Index tăng 12,5 điểm.","voice":"Ngọc Huyền (mới)"}' -o out.wav

# TTS stream chunked: wav header độ dài 0xFFFFFFFF rồi PCM s16le ("pcm" = PCM thô)
curl -sN localhost:8700/v1/audio/speech -H 'content-type: application/json' \
  -d '{"model":"nghitts","input":"Câu một. Câu hai.","stream_format":"audio"}' -o out-stream.wav

# TTS stream SSE: speech.segments {total, segments} · speech.segment {index, state running|done, ms, audio_s}
#   · speech.audio.delta {audio: base64 pcm s16le, sample_rate, text, segment} … speech.audio.done {usage}
curl -sN localhost:8700/v1/audio/speech -H 'content-type: application/json' \
  -d '{"model":"nghitts","input":"Câu một. Câu hai.","stream_format":"sse"}'

# STT
curl -s localhost:8700/v1/audio/transcriptions -F file=@a.wav -F model=stt-fast -F response_format=verbose_json
curl -sN localhost:8700/v1/audio/transcriptions -F file=@dai.wav -F model=stt-fast -F stream=true   # SSE transcript.text.delta/done

# Engine, giọng, clone giọng (chỉ engine có clone: true; bắt buộc consent=true, consent_by=<tên> chỉ để lưu kèm)
curl -s localhost:8700/v1/models
curl -s 'localhost:8700/v1/voices?model=nghitts'
curl -s localhost:8700/v1/voices -F name='Giọng của tôi' -F model=vieneu -F consent=true -F consent_by='Nguyễn Văn A' -F file=@mau.wav
curl -s -X DELETE localhost:8700/v1/voices/<id>
```

Lưu ý khi chạy curl trên Windows: để JSON có tiếng Việt trong file và dùng `--data-binary @file.json` (tránh lỗi mã hoá dòng lệnh).

Tham số TTS: `model, input, voice, response_format (wav|pcm), speed, stream_format (audio|sse), normalize (mặc định true)`.
Lỗi luôn dạng `{"error": {"message", "type", "code"}}` (400 tham số sai, 403 license, 404 model, 503 engine tắt).

## OpenAI Python SDK

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8700/v1", api_key="không-cần")

# TTS → file
with client.audio.speech.with_streaming_response.create(
        model="tts-fast", voice="Ngọc Huyền (mới)", input="Chào bạn, Claude đã hoàn thành công việc.",
        response_format="wav") as r:
    r.stream_to_file("out.wav")

# STT
with open("a.wav", "rb") as f:
    print(client.audio.transcriptions.create(model="stt-fast", file=f).text)

# STT stream (SSE)
with open("dai.wav", "rb") as f:
    for ev in client.audio.transcriptions.create(model="stt-fast", file=f, stream=True):
        print(ev.type, getattr(ev, "delta", "") or getattr(ev, "text", ""))
```

(SDK cũ không có `stream_format`: dùng `extra_body={"stream_format": "sse"}` hoặc gọi thẳng bằng `httpx`.)

## Xử lý bên trong

- **textnorm** (`app/textnorm/vi.py` + `lexicon.tsv`): số nguyên/thập phân (`12,5` → "mười hai phẩy năm"), `%`, tiền, ngày, giờ, số
  điện thoại, viết tắt, từ tiếng Anh (`build` → "bin", `Claude` → "Clốt"…). Thêm từ: sửa `lexicon.tsv` (khoá toàn chữ HOA phân biệt hoa/thường).
- **chunking**: tách câu (không cắt số thập phân, `TP.`…), gộp câu < 24 ký tự, cắt câu > 200 ký tự ở dấu phẩy/khoảng trắng.
- **Hàng đợi**: mỗi worker (theo url) một slot chạy; ưu tiên realtime > HTTP > batch. Sản xuất trước tối đa 2 đoạn;
  client ngắt kết nối → huỷ request tới worker.
- **Cache TTS**: `sha256(engine, voice, speed, câu đã chuẩn hoá)` → `.cache/tts/<hash>.wav` (theo từng câu).
- **STT**: peak-normalize 0,7, resample 16 kHz, viết hoa đầu câu; `stream=true` với audio > 12 s cắt theo VAD (`app/vad.py`).
  `postprocess=llm` thêm dấu câu bằng LLM (Qwen3-0.6B), lỗi thì giữ nguyên.
- **Worker STT**: `workers/stt_serve.py` (bản chép từ `hub/stt_serve.py`, hub cũ ở :8600 không bị đụng tới).
- **Giám sát**: `GET /events` (SSE: status, metrics, log, job), `GET /health`, `GET /v1/engines`.

## Kiểm thử

```bash
.venv/Scripts/python.exe -m pytest -q      # textnorm, chunking, audio, registry, api_openai (worker giả bằng respx, gồm SSE), realtime, vad
```

## Số đo e2e (máy dev i5-1340P, đang bận nhiều agent → có nhiễu)

Đoạn 3 câu, NghiTTS (sentence), cache xoá trước mỗi lần, 3 lần chạy:

| chế độ | thời gian tới audio đầu (TTFA) | tổng |
|---|---|---|
| không stream (trả cả file) | 1,11 / 1,15 / 1,96 s | = TTFA |
| `stream_format=sse` | 0,48 / 0,65 / 0,43 s | 1,73 / 1,89 / 1,45 s |
| `stream_format=audio` | 0,47 / 0,46 / 0,65 s | 1,27 / 1,27 / 2,20 s |

Lấy từ cache: ~54 ms. STT (8 câu FLEURS qua gateway): gipformer WER 2,7 % RTF 0,24; gipformer-int8 WER 4,3 % RTF 0,19.
Audio 61 s, `stream=true`: 14 đoạn VAD, đoạn đầu sau ~2,6 s, tổng ~19,9 s.
