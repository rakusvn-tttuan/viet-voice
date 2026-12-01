# Demo TTS tiếng Việt: VieNeu-TTS (v3 Turbo / v3 Nano) và kani-tts-370m-vie

Máy: i5-1340P (16 luồng), không GPU, Windows 11. Toàn bộ chạy CPU. Cache model ở `F:\tmp\viet-voice\.hf-cache`.

**Lưu ý đo đạc:** trong lúc đo, các agent khác cũng chạy trên cùng máy (CPU tổng 50-95%). Mọi RTF dưới đây bị nhiễu, nhiều khả năng cao hơn giá trị trên máy rảnh (README của VieNeu báo RTF 0.5-0.6 cho fp32 trên i5 gen 12). Nên đo lại khi máy rảnh trước khi kết luận cuối.

## 1. VieNeu-TTS (`vieneu/`)
- Repo: https://github.com/pnnbao97/VieNeu-TTS, license **Apache-2.0** (cho phép thương mại). v4 là bản đóng, chỉ có qua API trả phí; bản mở mới nhất là **v3 Turbo** (48 kHz). Có thêm **v3 Nano** (24 kHz, nhẹ hơn, chất lượng thấp hơn).
- Cài (torch-free, ONNX Runtime): `uv venv --python 3.12 .venv && uv pip install --python .venv/Scripts/python.exe vieneu psutil` (+ env cache ở `run-server.sh`). Repo clone ở `vieneu/repo/` (chỉ dùng `apps/openai_speech.py`).
- Chạy demo: `.venv/Scripts/python.exe bench.py fp32|int8 [v3turbo|v3nano]`, `demo.py` (3 giọng, clone, thẻ cảm xúc), `emo.py`.
- Output: `vieneu/out/*.wav` (s1..s3-*, voice-*, clone-*, emo-*).

| Cấu hình | SR | Nạp (có tải lần đầu) | RTF s1/s2/s3 (sau warm-up) | RAM đỉnh | Model trên đĩa |
|---|---|---|---|---|---|
| v3 Turbo fp32 | 48 kHz | 76 s | 1.34 / 1.37 / 1.45 | 1.4 GB | 679 MB (+87 MB codec) |
| v3 Turbo int8 | 48 kHz | 54 s | 1.98 / 1.10 / 1.08 | 0.9 GB | (cùng thư mục) |
| v3 Nano fp32 | 24 kHz | 93 s | 2.63 / 2.43 / 2.05 | 0.44 GB | 269 MB |

Luồng CPU: ONNX Runtime intra-op mặc định `min(cpu/2, 8)` = 8 luồng. int8 có thể kém/garbled nếu CPU không có AVX-512 VNNI (i5-1340P chỉ có AVX2-VNNI): kết quả int8 ở đây không nhanh hơn rõ rệt, cần người nghe kiểm tra chất lượng. Nano chậm hơn Turbo trong lần đo này, trái với README (do nhiễu CPU hoặc thiếu kernel tối ưu), chưa kết luận được.

Tính năng đã thử:
- 25 giọng có sẵn (`list_preset_voices()`); thử Mai Anh, Hải Đăng, Thùy Dung. Mỗi câu ~3.3-4.7 s audio, biên độ đỉnh 0.8-1.0 (không rỗng, không méo biên).
- Clone giọng: `infer(text, ref_audio="out/voice-Mai_Anh.wav")`, dùng file Mai Anh làm mẫu. Chạy được nhưng tốn 30-47 s cho 3 s audio (chi phí mã hoá giọng mẫu); nên `add_voice()` một lần rồi dùng theo tên.
- Thẻ cảm xúc `[cười]`, `[thở dài]`, `[hắng giọng]` (thử nghiệm): chạy không lỗi, độ dài audio chỉ đổi nhẹ (3.44 s không thẻ, 3.76 s với `[cười]`, 2.88 s với cả ba). Cần người nghe để biết thẻ có tạo tiếng cười/thở dài thật hay bị đọc bỏ qua.
- Server OpenAI-compatible: có sẵn trong repo (`apps/openai_speech.py`, hỗ trợ stream, `wav`/`pcm`, `GET /v1/voices`, `/v1/models`, `/health`).

**Server**: `bash F:/tmp/viet-voice/tts-vieneu/vieneu/run-server.sh` (127.0.0.1:**8601**, fp32, ONNX; `VIENEU_PRECISION=int8` để đổi). Đã thử: `/health` 200, `/v1/voices` 25 giọng, `POST /v1/audio/speech` voice `Mai Anh` (3.9 s audio mất 5.1 s) và `Hải Đăng`. Server đã tắt. Khi gọi curl từ Git Bash nên gửi JSON bằng `--data-binary @file` (tiếng Việt qua `-d` bị lỗi mã hoá).
- Mặc định bật watermark âm thanh (`VIENEU_WATERMARK=1`), tắt bằng `VIENEU_WATERMARK=0` nếu cần.

## 2. kani-tts-370m-vie (`kani/`)
- Model: https://huggingface.co/pnnbao-ump/kani-tts-370m-vie (716 MB, license **Apache-2.0**), code: https://github.com/pnnbao97/Kani-TTS-Vie. 4 giọng: `nam-mien-bac`, `nu-mien-bac`, `nam-mien-nam`, `nu-mien-nam`; 22.05 kHz; không clone, không thẻ cảm xúc.
- Cài khó: repo yêu cầu `nemo-toolkit[tts]` (codec NeMo nano). Trên Windows không có MSVC thì `texterrors` không build được. Cách xử lý: torch CPU + `nemo-toolkit==2.5.2 --no-deps` + cài tay phụ thuộc (lightning 2.5.5 để khớp `nv-one-logger`, numpy>=2, accelerate, wandb, jiwer, lhotse, ...) và `stubs.py` giả lập `texterrors`/`pyannote` (chỉ dùng cho ASR, không ảnh hưởng TTS). Môi trường `kani/.venv` (~vài GB) và rất mong manh; mọi script phải `import stubs` trước và chạy với `PYTHONPATH=.`.
- Model gốc nạp bf16, trên CPU rất chậm; bản fp32 nhanh hơn ~3 lần (`KANI_FP32=1`, mặc định trong `serve.py`).

| Cấu hình | SR | Nạp | RTF s1/s2/s3 | RAM đỉnh | Luồng |
|---|---|---|---|---|---|
| fp32 | 22.05 kHz | 13 s (sau khi đã tải) | 9.4 / 7.7 / 9.9 | 2.8 GB | 8 |
| bf16 (mặc định repo) | 22.05 kHz | - | 25-33 | - | 8 |

Kết luận: **không dùng được thời gian thực trên CPU** (RTF ~8-13, câu 5 s mất 40-50 s; README nói RTF 0.1-0.3 là cho GPU). Audio dài 4.4-6.2 s cho câu ~3.5-4.5 s nói tự nhiên, nghi có ngắt nghỉ dài, cần nghe.

**Server**: `bash F:/tmp/viet-voice/tts-vieneu/kani/run-server.sh` (127.0.0.1:**8605**, `serve.py`: `GET /health`, `GET /v1/voices`, `POST /v1/audio/speech` chỉ `wav`, `voice` nhận id giọng, 1 yêu cầu một lúc). Đã thử: voice `nu-mien-bac` trả wav 5.4 s sau 41.7 s. Server đã tắt. Output: `kani/out/`.

## Nhận xét chất lượng
Chưa nghe được; chỉ kiểm tra file không rỗng, độ dài hợp lý, không lỗi. Cần người nghe thử: giọng tiếng Việt (dấu, số `12,5`, `VN-Index`), thẻ cảm xúc, bản int8 và Nano của VieNeu.

## Ứng dụng gợi ý
1. Giọng báo tin cho Claude Code: VieNeu v3 Turbo qua server 8601 (nếu RTF <1 khi máy rảnh), câu ngắn "xong việc" ~4-5 s chờ.
2. Bản tin thị trường/podcast ngắn phát lại từ file wav tạo trước (batch, không cần realtime), 48 kHz chất lượng tốt.
3. Đọc thông báo build/test lỗi: tạo sẵn mẫu câu rồi cache wav theo nội dung.
4. Clone giọng riêng một lần (`add_voice` + `save_voices`) cho trợ lý có giọng ổn định.
5. Kani chỉ hợp xử lý offline/GPU; trên máy này không nên dùng cho tương tác.

## Vấn đề gặp và cách xử lý
- Máy bận do agent khác chạy song song → RTF nhiễu, ghi chú ở đầu.
- `nemo-toolkit[tts]` không cài thẳng được (texterrors cần MSVC, lightning/one-logger lệch phiên bản) → `--no-deps` + stub (xem trên).
- `demo.py` lỗi cuối khi ghi JSON do mã hoá cp1252 → đã sửa `encoding="utf-8"` (file kết quả gốc bị ghi dở, số liệu lấy từ log).
- HF cache cảnh báo symlink trên Windows (vô hại, tốn thêm đĩa).
