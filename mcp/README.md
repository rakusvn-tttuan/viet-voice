# viet-voice MCP server

MCP server (stdio, Python 3.12, SDK `mcp` 1.x / FastMCP) để Claude Code hoặc agent khác dùng TTS/STT tiếng Việt qua gateway `viet-voice`.
Server chỉ là lớp mỏng gọi HTTP tới gateway (OpenAI-compatible), không nạp model.

## Tool

| Tool | Việc làm |
|---|---|
| `speak(text, voice=None, model="tts-fast", play=True)` | `POST /v1/audio/speech`, lưu wav vào `F:/tmp/viet-voice/.cache/mcp/`, phát nền bằng PowerShell `System.Media.SoundPlayer` (không chặn tool). Trả đường dẫn wav + thời gian tổng hợp. |
| `transcribe(path, model="stt-fast")` | `POST /v1/audio/transcriptions` với file audio trên máy. |
| `list_voices(model=None)` | `GET /v1/voices`. |
| `list_engines()` | `GET /v1/models`. |
| `clone_voice(name, path, consent, model="vieneu")` | `POST /v1/voices`. **Từ chối nếu `consent` không phải `True`** (chỉ clone khi chủ giọng đồng ý). |

Gateway tắt thì tool trả lỗi rõ ràng kèm cách bật.

## Chuẩn bị

1. Bật gateway:
   ```
   cd F:/tmp/viet-voice/gateway && uv run uvicorn app.main:app --port 8700
   ```
2. Cài phụ thuộc cho MCP (cache trên F:):
   ```
   export UV_CACHE_DIR=F:/tmp/viet-voice/.uv-cache
   cd F:/tmp/viet-voice/mcp && uv sync
   ```

## Đăng ký với Claude Code (tự chạy, chưa được chạy sẵn)

```
claude mcp add viet-voice -- uv --directory F:/tmp/viet-voice/mcp run server.py
```

Kèm biến môi trường (tuỳ chọn) bằng `-e`:

```
claude mcp add viet-voice -e VV_GATEWAY=http://127.0.0.1:8700 -e UV_CACHE_DIR=F:/tmp/viet-voice/.uv-cache -- uv --directory F:/tmp/viet-voice/mcp run server.py
```

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `VV_GATEWAY` | `http://127.0.0.1:8700` | địa chỉ gateway |
| `VV_MCP_CACHE` | `F:/tmp/viet-voice/.cache/mcp` | nơi lưu wav của `speak` |
| `VV_TIMEOUT` | `120` | timeout HTTP (giây) |
| `UV_CACHE_DIR` | (của uv) | nên đặt `F:/tmp/viet-voice/.uv-cache` để không ghi vào C: |

Kiểm tra: `claude mcp list`, rồi trong Claude Code nhờ "đọc câu này bằng speak".

## Test

```
export UV_CACHE_DIR=F:/tmp/viet-voice/.uv-cache
cd F:/tmp/viet-voice/mcp && uv run pytest -q
```

Test dùng `respx` giả gateway (không cần gateway thật) cho cả 5 tool, gồm: gateway tắt, lỗi định dạng OpenAI, từ chối clone khi thiếu consent.

## Lưu ý

- Đã ghim `mcp<2` vì `mcp` 2.x đổi tên `FastMCP` thành `MCPServer`.
- `play=True` chỉ hoạt động trên Windows; nơi khác dùng `play=False` rồi tự phát file trả về.
- Định dạng request `clone_voice` (`file`, `name`, `model`, `consent` dạng multipart) là suy đoán theo §3 của `docs/std.md`; đối chiếu lại khi gateway có route `POST /v1/voices` thật.
