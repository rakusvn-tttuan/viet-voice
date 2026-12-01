# Viet Voice Lab — trang demo chọn provider TTS/STT

```bash
node F:/tmp/viet-voice/hub/server.mjs        # mở http://127.0.0.1:8600
```
Không cần cài gì thêm (Node thuần). Bật/tắt server của từng provider ngay trên trang.

| Tab | Làm gì |
|---|---|
| Đọc (TTS) | nhập câu hoặc chọn 3 câu chuẩn → chọn nhiều provider → nghe lần lượt, xem thời gian, kHz, RTF; "Gửi sang STT" để kiểm tra chéo |
| Nghe (STT) | đầu vào: bộ thử FLEURS (có câu chuẩn) · tải file · ghi âm micro · kết quả TTS → chọn nhiều engine → transcript, RTF, WER, chỗ sai tô đỏ/xanh |
| Mẫu có sẵn | nghe các wav các demo đã tạo, kể cả khi server tắt |

- Đăng ký provider: `providers.json` (TTS = server OpenAI `/v1/audio/speech` + lệnh `start`; STT = 3 server thường trú `stt_serve.py` chạy trong venv tương ứng: onnx :8611, torch :8612, wyoming :8613).
- `stt_serve.py` giữ model trong RAM giữa các lần gọi; chuẩn hoá âm lượng (peak 0.7) trước khi nhận dạng.
- Log từng server: `hub/logs/<tts|stt>-<id>.log`. Tắt hub bằng Ctrl+C sẽ tắt luôn các server nó đã bật.
