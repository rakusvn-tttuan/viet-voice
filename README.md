# viet-voice — demo TTS/STT tiếng Việt chạy local (CPU)

Một repo chung cho mọi provider: mỗi thư mục là một demo có script cài đặt, bench, server
OpenAI-compatible và README riêng; `hub/` là trang demo chọn qua lại provider + input, có giám sát realtime.

```bash
./setup-upstream.sh                      # clone các repo gốc đúng commit (upstream.tsv)
# cài từng provider theo README trong thư mục của nó (uv, PyTorch CPU, model tải vào .hf-cache)
node hub/server.mjs                      # http://127.0.0.1:8600
```

| Thư mục | Provider | Loại | Cổng server |
|---|---|---|---|
| `tts-vieneu/vieneu` | VieNeu-TTS v3 Turbo | TTS | 8601 |
| `tts-vieneu/kani` | kani-tts-370m-vie | TTS | 8605 |
| `tts-vietvoice/vietvoice` | VietVoice-TTS | TTS | 8602 |
| `tts-vietvoice/viet-tts` | viet-tts (dangvansam) | TTS | 8603 |
| `wyoming` | wyoming-vietnamese (NghiTTS / ZeroTTS + Zipformer / Gipformer, Docker) | TTS + STT | 8604 (proxy), 10300/10301 (Wyoming) |
| `stt` | Gipformer, PhoWhisper, ChunkFormer, viet-asr, PhoASR | STT | 8611 (onnx), 8612 (torch), 8613 (wyoming) qua `hub/stt_serve.py` |
| `stt-testset` | 15 câu FLEURS vi_vn + `refs.tsv` (tạo lại bằng `pick.py`) | dữ liệu | – |
| `hub` | trang demo + giám sát | web | 8600 |

Không đưa vào git: repo gốc (clone lại bằng script), venv, cache model, file wav/log (chạy lại demo để tạo).
`BRIEF-COMMON.md` là quy ước chung khi dựng từng demo (câu thử chuẩn, cách đo RTF/WER, giao diện server).
Kiểm tra license từng model trong README của provider trước khi dùng thương mại.
