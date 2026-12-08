# Gateway — bố cục mã và giao diện nội bộ (hợp đồng giữa các agent)

Đọc kèm `docs/std.md`. Mọi agent tuân thủ đúng tên module/chữ ký dưới đây để code ghép được với nhau.

## Dự án
- `gateway/` là uv project (Python 3.12), `pyproject.toml` + `uv.lock`. Chạy: `cd gateway && uv run uvicorn app.main:app --host 127.0.0.1 --port 8700`.
- Phụ thuộc chính: `fastapi`, `uvicorn[standard]`, `httpx`, `pyyaml`, `numpy`, `soxr`, `onnxruntime`, `python-multipart`, `psutil`; test: `pytest`, `pytest-asyncio`, `respx`.
- Env cache bắt buộc: `UV_CACHE_DIR=F:/tmp/viet-voice/.uv-cache`, `HF_HOME=F:/tmp/viet-voice/.hf-cache`.
- `ROOT` = gốc repo (`F:\tmp\viet-voice`), tính từ vị trí file, không hard-code.

## Module và chủ sở hữu
| File | Chủ | Nội dung |
|---|---|---|
| `app/main.py` | core | tạo `app`, include router: `api_openai`, `api_history`, `admin`, middleware `AuditMiddleware`, và `app.realtime.router` nếu import được (try/except ImportError → log cảnh báo); mount `ui/` tĩnh tại `/` (html=True) |
| `app/config.py` | core | `ROOT`, `load_registry() -> Registry` đọc `engines.yaml` (đọc lại khi file đổi mtime) |
| `app/registry.py` | core | `Engine` (dataclass theo manifest), `Registry.get(id)`, `Registry.resolve(model: str\|None, kind: "tts"\|"stt", realtime: bool=False) -> Engine` (alias `tts-fast`… và fallback), `Registry.health(engine) -> bool` (cache 2 s) |
| `app/audio.py` | core | `decode_wav(bytes) -> (np.float32 mono, sr)` (PCM16/float32/extensible); `encode_wav(f32\|pcm16 bytes, sr) -> bytes`; `wav_stream_header(sr) -> bytes`; `resample(x, sr_in, sr_out)` (soxr); `to_pcm16(x) -> bytes`; `from_pcm16(bytes) -> f32`; `peak_normalize(x, peak=0.7)` |
| `app/textnorm/vi.py`, `app/textnorm/lexicon.tsv` | core | `normalize_vi(text) -> str` |
| `app/chunking.py` | core | `split_sentences(text, max_chars=200) -> list[str]` |
| `app/services.py` | core | **API dùng chung** (bên dưới) |
| `app/api_openai.py` | core | `/v1/models`, `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/voices*` |
| `app/containers.py` | core | start/stop container engine qua docker-proxy (`VV_DOCKER_URL`), danh sách cho phép = `container` của engine + phụ thuộc compose |
| `app/settings.py` · `app/api_settings.py` | core | cài đặt LLM (provider openai/anthropic, khoá/access token) trong `VV_DATA/settings.json`; `/v1/settings*` |
| `app/history.py` | core | kho SQLite + file của lịch sử chuyển đổi và nhật ký thao tác (`VV_DATA`); `store()`, `client_of()` |
| `app/api_history.py` | core | `/v1/history*`, `/v1/audit`, tác vụ nền `async=true` (`spawn`, `accepted`), `purge_loop` (chạy trong lifespan) |
| `app/audit.py` | core | middleware ASGI ghi nhật ký thao tác; endpoint gắn `request.state.audit = {ref, detail}` |
| `app/admin.py` | core | `/health`, `/v1/engines`, start/stop, `/events` SSE (status, metrics, log, job), `/api/testset`, `/files/…`, supervisor tiến trình (port từ `hub/server.mjs`) |
| `app/vad.py` | realtime | `Vad` (bên dưới) |
| `app/realtime/__init__.py` (+ module con) | realtime | `router` có `WS /v1/realtime`; logic phiên, chế độ transcription/agent |
| `ui/index.html` | core | UI hub chuyển sang gọi gateway; nav có link **Realtime** → `/realtime.html` |
| `ui/realtime.html` | realtime | trang mic realtime: chuyển chế độ nhận dạng ⇄ voice agent |
| `tests/test_*.py` | mỗi agent test phần của mình | |

## `app/services.py` — chữ ký cố định
```python
@dataclass
class AudioChunk:
    pcm: bytes            # s16le mono
    sample_rate: int
    engine: str           # engine id thực chạy
    text: str             # câu tương ứng (đã chuẩn hoá)
    cached: bool = False
    ms: float = 0.0
    index: int = -1       # thứ tự đoạn trong input

@dataclass
class SttResult:
    text: str
    engine: str
    ms: float             # thời gian nhận dạng
    audio_s: float

PRIORITY_REALTIME, PRIORITY_HTTP, PRIORITY_BATCH = 0, 1, 2

async def tts_stream(text: str, model: str | None = None, voice: str | None = None, speed: float = 1.0,
                     normalize: bool = True, priority: int = PRIORITY_HTTP,
                     on_progress: Callable[[dict], None] | None = None) -> AsyncIterator[AudioChunk]:
    """Chuẩn hoá → tách câu → mỗi câu: cache hoặc gọi worker (native stream nếu có) → yield chunk ngay.
    Hủy (aclose/cancel) phải dừng request đang chạy tới worker.
    on_progress: {"type":"plan","total","segments"} rồi {"type":"segment","index","total","state":"running"|"done",…};
    job dashboard mang `segments: {total, done, current}` khi có nhiều đoạn."""

async def tts_full(text: str, **kw) -> tuple[bytes, dict]:   # (wav bytes, meta: engine, sample_rate, ms, audio_s, cached)

async def stt(audio: np.ndarray, sample_rate: int, model: str | None = None,
              priority: int = PRIORITY_HTTP) -> SttResult:
    """peak-normalize, resample 16 kHz, gửi worker, viết hoa đầu câu."""

async def llm_stream(messages: list[dict], model: str | None = None,
                     max_tokens: int = 200) -> AsyncIterator[str]:
    """OpenAI-compatible chat (engines.yaml: llm). Thêm '/no_think' cho Qwen3, lọc bỏ <think>…</think>. yield text delta."""

def job(kind: str, engine: str, label: str) -> AsyncContextManager[dict]:
    """Ghi nhận một job cho dashboard (/events 'job'); dict trả về để gán audio_s, rtf, text."""
```
Hàng đợi: mỗi engine một hàng ưu tiên (heap) + 1 slot chạy (CPU). Realtime chen trước.

## `app/vad.py`
```python
class Vad:
    def __init__(self, sample_rate: int = 16000, threshold: float = 0.5,
                 silence_ms: int = 600, prefix_ms: int = 300, min_speech_ms: int = 250): ...
    def feed(self, pcm: np.ndarray) -> list[tuple[str, int, np.ndarray | None]]:
        """Nhận float32 16 kHz bất kỳ độ dài. Trả các sự kiện theo thứ tự:
        ("start", t_ms, None) · ("end", t_ms, segment_f32 gồm cả prefix) ."""
    def current_segment(self) -> np.ndarray | None: """đoạn đang nói dở (cho partial)"""
    def reset(self): ...
```
Silero VAD ONNX (`snakers4/silero-vad`, file `silero_vad.onnx`, tải vào `F:/tmp/viet-voice/.cache/models/`); lỗi tải → VAD năng lượng (RMS + ngưỡng thích nghi).
`api_openai` dùng `Vad` để cắt audio dài khi `stream=true` (import lười; chưa có thì cắt cửa sổ 20 s chồng 0,5 s).

## Quy ước
- Lỗi trả về dạng OpenAI `{"error": {...}}`.
- Log bằng `logging`, UTF-8.
- Không sửa file của agent khác; cần thay đổi giao diện → ghi vào cuối file này mục "Đề nghị thay đổi" và báo trong báo cáo.

## Đề nghị thay đổi
- (core) `engines.yaml`: thêm trường tuỳ chọn `samples: <thư mục>` cho engine TTS (hiện admin đoán từ thư mục của `start`, riêng nghitts hard-code `wyoming/`).
- (core) Worker STT chạy từ `workers/stt_serve.py` (bản chép của `hub/stt_serve.py`); `tests/conftest.py` có fixture autouse `env` chỉ áp dụng cho test core (test_api_openai, test_history, test_containers, test_settings, test_registry, test_chunking_audio, test_textnorm).
- (realtime) Phụ thuộc: không cần thêm gì ngoài danh sách có sẵn (`onnxruntime`, `soxr`, `numpy`, `httpx`, `uvicorn[standard]` kéo theo `websockets`). Test dùng `websockets` (đã có qua `uvicorn[standard]`).
- (realtime) `Vad` có thêm (ngoài hợp đồng): `force_end()`, `trailing_silence_ms`, `now_ms()`, `backend`; sự kiện `("end", t, None)` = đoạn quá ngắn, bị bỏ. `api_openai` nếu dùng `Vad` cho `stream=true` cần bỏ qua `seg is None`.
- (realtime) `session.py` gọi `app.services.stt/llm_stream/tts_stream` và `app.config.load_registry().resolve(...)` (lấy sample rate TTS cho `session.updated`); không đụng gì khác của core.
