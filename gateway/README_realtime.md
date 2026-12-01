# Realtime: nhận dạng trực tiếp + voice agent

`WS /v1/realtime` (tập con của OpenAI Realtime, hợp đồng gốc ở `docs/std.md` mục 4). Một phiên vừa **nhận dạng trực tiếp**
(chữ hiện ngay khi nói) vừa làm **voice agent** (nghe, hỏi LLM, đọc câu trả lời bằng TTS); đổi qua lại bất cứ lúc nào
trong cùng phiên bằng `session.update {mode}`.

- Mã: `app/vad.py` (VAD), `app/realtime/` (`router.py`, `session.py`, `sentences.py`), UI `ui/realtime.html`
  (<http://127.0.0.1:8700/realtime.html>).
- Test: `tests/test_vad.py`, `tests/test_realtime.py` (chạy bằng `services` giả, không cần engine);
  `tests/realtime_e2e.py` chạy thật với gateway đang bật.

## Giao thức

Âm thanh vào: PCM16 mono little-endian, base64, mặc định 16 kHz (`input_sample_rate` khác 16 kHz thì gateway tự resample).
Cũng nhận khung **nhị phân** (PCM16 thô) cho client không muốn base64. Âm thanh ra: PCM16 mono base64, `sample_rate` đi kèm
mỗi khung (theo engine TTS). Query tuỳ chọn khi mở socket: `?mode=agent&stt_model=…&tts_model=…&voice=…&llm_model=…`.
Header `Sec-WebSocket-Protocol: realtime` được chấp nhận.

Client → server

| Sự kiện | Nội dung |
|---|---|
| `session.update` | `session`: `mode` (`transcription`\|`agent`), `stt_model`, `tts_model`, `voice`, `llm_model`, `instructions` (system prompt của agent), `vad` `{threshold, silence_ms, prefix_ms}`, `input_sample_rate`, `partials` (bật/tắt chữ tạm). Đổi `mode` áp dụng từ **lượt nói kế tiếp**; chuyển sang `transcription` khi agent đang trả lời thì câu trả lời bị hủy. |
| `input_audio_buffer.append` | `audio`: base64 PCM16. Khuyên gửi khung 20–40 ms. |
| `input_audio_buffer.commit` | chốt ngay đoạn đang nói (không chờ im lặng). |
| `input_audio_buffer.clear` | bỏ đoạn đang thu, reset VAD. |
| `response.cancel` | ngắt câu trả lời đang chạy. |
| `response.create` | `text`: hỏi agent bằng chữ (khỏi cần nói). |

Server → client

| Sự kiện | Nội dung |
|---|---|
| `session.created` / `session.updated` | `session`: cấu hình hiện tại + `tts_sample_rate`, `vad_backend` (`silero`\|`energy`). |
| `input_audio_buffer.speech_started` | `item_id`, `audio_start_ms` (mốc trong luồng âm thanh). Bắn sau ~100 ms tiếng nói liên tục. |
| `input_audio_buffer.speech_stopped` | `item_id`, `audio_end_ms`, `discarded` (true: quá ngắn, bỏ). |
| `conversation.item.input_audio_transcription.delta` | chữ **tạm** (mỗi ~1 s âm thanh, nhận dạng lại cả đoạn đang nói): `delta` (phần thêm vào; nếu hypothesis mới không nối tiếp hypothesis cũ thì `delta` là toàn văn và `replace: true`), `text` (toàn văn hiện tại — UI dùng trường này), `partial: true`. |
| `conversation.item.input_audio_transcription.completed` | `item_id`, `transcript`, `stt_ms` (thời gian engine), `wait_ms` (từ lúc hết câu tới lúc có chữ, gồm chờ hàng đợi), `audio_s`, `engine`, `mode` (mode lúc bắt đầu nói). |
| `response.created` | `response.id`. (chỉ mode agent) |
| `response.text.delta` | `response_id`, `delta` (token LLM). |
| `response.audio.delta` | `response_id`, `audio` (base64 PCM16), `sample_rate`, `engine`, `text` (câu tương ứng). Mỗi câu LLM xong là đọc ngay, không chờ cả đoạn. |
| `response.audio_transcript.done` | toàn văn câu trả lời. |
| `response.cancelled` | `response_id`, `reason`: `barge_in` (người dùng nói chen) \| `client` \| `mode_change` \| `superseded`. Client nên dừng phát và xoá hàng đợi âm thanh ngay. |
| `response.done` | `response {id, status: completed\|cancelled\|failed, transcript}`, `usage {llm_ms, llm_first_ms, ttfb_ms, tts_ms, stt_ms, endpoint_ms, audio_chunks}`. |
| `error` | `error {message, code, type}`; **không đóng socket**. Mã: `stt_error`, `llm_error`, `tts_error`, `invalid_event`, `unknown_event`, `invalid_mode`, … |

Định nghĩa số đo: `ttfb_ms` = từ lúc server phát `speech_stopped` tới khi có khung audio đầu tiên (gồm STT cuối + LLM tới hết câu
đầu + TTS câu đầu). Người dùng thực sự chờ thêm `endpoint_ms` (thời gian im lặng VAD để chốt câu, mặc định 600 ms).
`llm_ms`: từ lúc gọi LLM tới hết luồng; `tts_ms`: tổng thời gian trong `tts_stream` (gồm chờ hàng đợi TTS).

### Hành vi cần biết

- **VAD**: Silero v5 ONNX (`.cache/models/silero_vad.onnx`, 2,2 MB, tải một lần từ GitHub, TLS bình thường, ghim sha256); không
  tải/nạp được thì VAD năng lượng (RMS so với nền ồn thích nghi). `silence_ms` mặc định 600 ms: giọng đọc chậm (như bộ FLEURS)
  hay ngừng > 600 ms giữa câu nên bị tách thành nhiều lượt; muốn gộp thì tăng (`vad.silence_ms: 1000`).
- **Chữ tạm không làm tắc hàng đợi**: mỗi phiên tối đa **một** lần nhận dạng tạm đang chạy; engine chưa trả lời kịp thì bỏ nhịp,
  quá 5 s thì hủy; không phát chữ tạm khi người nói đã im > 300 ms (câu sắp chốt). Chữ chốt luôn đi với `PRIORITY_REALTIME`.
  Phiên nhận dạng tạm của cửa sổ dài chỉ lấy 20 s cuối.
- **Barge-in**: người dùng bắt đầu nói (mode agent) → hủy LLM + TTS đang chạy (đóng luôn request tới worker), gửi
  `response.cancelled` rồi `response.done` (`status: cancelled`). Câu trả lời dở được ghi vào lịch sử như đã nói tới đó.
  Dùng loa ngoài mà không có khử vọng âm thì tiếng loa lọt vào micro sẽ tự ngắt chính nó: UI bật `echoCancellation`.
- **Lịch sử hội thoại** giữ 20 tin gần nhất của phiên. System prompt: `instructions` > `engines.yaml: llm.system`.
- LLM nhỏ (Qwen3-0.6B) hay lặp lại câu người dùng / trả lời sai: cần model lớn hơn để dùng thật.

## Ví dụ client Python

```python
import asyncio, base64, json, numpy as np, websockets

async def main(pcm16_16k: bytes):          # PCM16 mono 16 kHz, kèm ~1,5 s im lặng ở cuối
    async with websockets.connect("ws://127.0.0.1:8700/v1/realtime", max_size=None) as ws:
        await ws.send(json.dumps({"type": "session.update",
                                  "session": {"mode": "agent", "tts_model": "nghitts", "vad": {"silence_ms": 800}}}))

        async def feed():
            step = 16000 * 40 // 1000 * 2                       # khung 40 ms
            for i in range(0, len(pcm16_16k), step):
                await ws.send(json.dumps({"type": "input_audio_buffer.append",
                                          "audio": base64.b64encode(pcm16_16k[i:i + step]).decode()}))
                await asyncio.sleep(0.04)                       # đúng nhịp thời gian thật
        sender = asyncio.create_task(feed())
        out = bytearray()
        async for raw in ws:
            ev = json.loads(raw)
            t = ev["type"]
            if t.endswith("transcription.delta"):
                print("…", ev["text"])
            elif t.endswith("transcription.completed"):
                print("bạn:", ev["transcript"], f'({ev["stt_ms"]:.0f} ms)')
            elif t == "response.text.delta":
                print(ev["delta"], end="", flush=True)
            elif t == "response.audio.delta":
                out += base64.b64decode(ev["audio"])            # PCM16, ev["sample_rate"] Hz
            elif t == "response.cancelled":
                out.clear()                                     # barge-in: bỏ phần chưa phát
            elif t == "response.done":
                print("\n", ev["usage"])
                break
            elif t == "error":
                print("lỗi:", ev["error"])
        sender.cancel()

# asyncio.run(main(open("speech.pcm", "rb").read()))
```

Đổi chế độ giữa phiên: gửi `{"type": "session.update", "session": {"mode": "transcription"}}` (hoặc `"agent"`).
Chạy thử có sẵn: `cd gateway && .venv/Scripts/python.exe tests/realtime_e2e.py` (xem `--help`: `--scenario`, `--file`,
`--stt/--tts/--voice/--llm`, `--silence-ms`, `--json`).

## Số đo (máy dev i5-1340P, CPU, 30-11-2026)

**Máy đang bận**: lúc đo CPU toàn máy 50–70% do các agent khác chạy benchmark, nên mọi con số dưới đây là cận trên, dao động
2–4 lần giữa các lần chạy (ví dụ `stt_ms` của cùng một câu 1,0 s ↔ 4,9 s). Đo bằng `tests/realtime_e2e.py`, gửi đúng nhịp thời
gian thật, có một lượt khởi động bỏ qua (engine nạp model ở lần đầu: lượt đầu STT tốn thêm ~8 s), `silence_ms=1000`,
STT mặc định (`gipformer`), TTS `nghitts`, LLM `qwen3-asmcmp:latest` (Qwen3-0.6B Q8_0 trong Ollama).

| Chỉ số | Kết quả |
|---|---|
| Silero VAD | 0,25 ms / khung 32 ms, RTF 0,008 (VAD năng lượng RTF 0,0008) |
| Hai câu ghép cách 1 s im lặng | ra đúng 2 đoạn (test `test_vad.py`, cả Silero lẫn năng lượng) |
| **Nhận dạng**: chữ tạm đầu tiên sau lúc bắt đầu nói | 1,2–1,6 s (1 s âm thanh + một lần STT) |
| Nhận dạng: chữ chốt sau `speech_stopped` | 1,6–2,0 s cho câu 8–12 s (`stt_ms` 1,2–1,4 s, RTF ≈ 0,13); tới 4 s khi máy rất bận |
| Nhận dạng: WER 5 câu FLEURS (qua WS) | 1,5 % (một lỗi "Blog" → "Lo") |
| **Agent**: STT cuối | 1,0–1,3 s (tới 4,9 s khi bận) |
| Agent: LLM token đầu (`llm_first_ms`) | 3,6–7 s (một mình, câu ngắn: 0,3–0,7 s; câu của FLEURS dài, viết hoa → nhiều token, máy bận) |
| Agent: `llm_ms` cả câu trả lời | 5,9–11 s |
| Agent: TTS (nghitts) cho 1 câu | 1,1–2,5 s |
| **Agent: `ttfb_ms` (hết câu nói → audio đầu)** | **9–16 s trên máy bận**; cộng thêm `silence_ms` người dùng mới nghe. Không dùng hội thoại được ở mức này. |
| Barge-in | `response.cancelled` ngay (1–3 ms) sau `speech_started`; `speech_started` bắn ~100 ms sau lúc bắt đầu nói; LLM và TTS đều bị hủy (test) |
| Đổi mode giữa phiên | transcription → agent → transcription trong một socket, chạy đúng; về lại transcription không còn phản hồi agent |

Muốn agent nhanh hơn: LLM chạy GPU hoặc model nhỏ có prefix cache, tắt `partials` khi chạy agent (đỡ tranh CPU với STT),
`silence_ms` 400–500 nếu người nói nói liền mạch, TTS `nghitts` (RTF 0,4) thay vì engine chất lượng.
