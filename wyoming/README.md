# wyoming-vietnamese — demo Docker (STT + TTS tiếng Việt qua giao thức Wyoming)

Repo: https://github.com/luuquangvu/wyoming-vietnamese (**MIT**, dùng thương mại được; từng model có license riêng, cần kiểm tra trước khi phát hành sản phẩm).
Một container Docker gồm STT (sherpa-onnx: Zipformer 30M hoặc Gipformer 1.5 68M) + TTS (NghiTTS/VITS 22,05 kHz qua sherpa-onnx, hoặc ZeroTTS 48 kHz qua GGML), nói chuyện bằng Wyoming protocol (TCP) để cắm vào Home Assistant (Assist). **Mỗi container chỉ chạy 1 engine STT + 1 engine TTS trên 1 cổng duy nhất** (không có 10300/10200 tách riêng), nên demo dựng 2 container.

## Cài đặt / chạy lại

```bash
cd /f/tmp/viet-voice/wyoming
docker compose up -d            # wyoming-a :10300 (zipformer + nghitts), wyoming-b :10301 (gipformer + zerotts)
docker compose stop             # dừng (không xoá image)
docker start wyoming-a wyoming-b   # bật lại sau khi đã tạo container
```
- Image: `ghcr.io/luuquangvu/wyoming-vietnamese:latest` (565 MB, do Docker quản lý). Model + cache mount từ `F:\tmp\viet-voice\wyoming\data\{a,b}-{cache,models}` (A 211 MB, B 485 MB models + 324 MB cache).
- `docker-compose.yaml` đặt `OFFLINE=true` (model nạp từ cache) và `TTS_CACHE_ENABLED=false` (để đo RTF thật, không trúng cache TTS).
- Client: `.venv` (uv, Python 3.12) có `wyoming`, `jiwer`, `soundfile`, `scipy`. Tạo lại: `uv venv --python 3.12 .venv && uv pip install --python .venv/Scripts/python.exe wyoming jiwer soundfile scipy huggingface_hub`.

### Vấn đề gặp: mạng công ty chặn tải model trong container
Container tự tải model từ HuggingFace và `nghitts.app` nhưng bị SSL inspection (`self-signed certificate in certificate chain`) → khởi động lỗi. Không tắt kiểm tra TLS; thay vào đó tải model **trên Windows** bằng `prefetch.py` (huggingface_hub + `curl --ssl-revoke-best-effort`, kiểm SHA-256 như app yêu cầu; Python `urllib` bị Cloudflare trả 403 nên dùng curl) rồi đặt vào `data/*-cache` đúng bố cục của container, chạy `OFFLINE=true`. Chạy `.venv/Scripts/python.exe -I prefetch.py` để tải lại.

## Dùng client

```bash
PY=.venv/Scripts/python.exe
$PY wyoming_client.py info --port 10300                       # liệt kê model/giọng
$PY wyoming_client.py stt  --port 10300 --normalize 0.7 --tag zipformer   # nhận dạng ../stt-testset/*.wav -> WER + RTF
$PY wyoming_client.py stt  --port 10301 --normalize 0.7 --tag gipformer
$PY wyoming_client.py tts  --port 10300 --tag a               # 3 câu chuẩn -> out/a_s1..3.wav (out/s1..3.wav là bản NghiTTS)
$PY wyoming_client.py tts  --port 10301 --tag b               # ZeroTTS 48 kHz
```
Kết quả JSON ở `out/`. Client tự đọc wav (kể cả float32), đổi về 16 kHz/16-bit mono, gửi từng chunk 100 ms.

## Số liệu (i5-1340P, CPU, 16 luồng; máy **đang bị các agent khác chạy tải song song** — RTF thực tế có thể tốt hơn, import scipy cũng mất 70 s lúc đó)

### STT (15 câu FLEURS vi_vn, 153 s audio; WER chuẩn hoá chữ thường, bỏ dấu câu, jiwer)
| engine | model | nạp | WER | RTF | RAM container | model trên đĩa |
|---|---|---|---|---|---|---|
| zipformer | hynt/Zipformer-30M-RNNT-6000h (int8) | 6,5 s | **4,7 %** | 0,26 | ~0,4–0,7 GB (cả STT+TTS) | 29 MB |
| gipformer | g-group-ai-lab/gipformer1.5-68M-rnnt (int8) | 19 s | **5,5 %** | 0,25 | ~0,7–1,0 GB | ~80 MB |

RTF đo từ lúc gửi xong audio đến lúc có transcript (server chạy 16 luồng; không gồm thời gian truyền chunk). Câu số/tên riêng/từ tiếng Anh dễ sai ("Claude" → "lon/loan", "VN-Index" → "việt nam index", "build" → "bill"): số được đọc thành chữ ("mười hai phẩy năm") nên WER so với văn bản có chữ số bị tính là lỗi.

**Lưu ý quan trọng:** bộ test FLEURS có mức âm nhỏ (peak ≈ 0,11, rms ≈ 0,01). Gửi nguyên → cả hai model chỉ trả 1 ký tự (`<`, `ừ`), WER 100 %. **Chuẩn hoá peak về 0,7 (`--normalize 0.7`) → WER 5 %.** Khi tích hợp micro thật cần AGC/chuẩn hoá âm lượng (Home Assistant satellite thường đã có).

### TTS (3 câu chuẩn, đo sau 1 lần warm-up; RTF = thời gian tổng hợp / độ dài audio)
| engine/giọng | sample rate | RTF 3 câu | thời gian tới audio đầu | nạp model | ghi chú |
|---|---|---|---|---|---|
| **nghitts** / Ngọc Huyền (mới) | 22 050 | 0,24 / 0,34 / 0,57 (TB **0,39**) | 0,6–2,3 s | ~5,5–7,5 s/giọng | `out/s1..s3.wav` |
| zerotts q8_0 (auto) / Mai Chi | 48 000 | 7,8 / 8,1 / 7,8 → lần 2: 8,0 / 12,5 / 9,4 (TB **8–10**) | 1,4–3,4 s | 28 s (+19 s nạp STT) | `out/b_s*.wav` |
| zerotts q8_0, 8 luồng | 48 000 | TB 9,4 | 1,8–3,3 s | | không khá hơn |
| zerotts `ZEROTTS_QUALITY=low` (q4-hybrid) | 48 000 | 2,5 / 3,1 / 2,2 (TB **2,6**) | 0,8–1,4 s | | `out/blow_s*.wav` |

Kết luận: **chỉ NghiTTS đạt RTF < 1 trên máy này** (CPU này có AVX2, không AVX-512; README nói ZeroTTS "vừa đủ" trên AVX2 — ở đây vẫn chậm hơn thời gian thực kể cả ở mức `low`, một phần do máy bị chia tải). Nên dùng NghiTTS cho thông báo; ZeroTTS chỉ hợp để tạo audio sẵn/offline. Số luồng: `CPU_THREADS` (mặc định = 16; ZeroTTS tự chia 12 GGML + 4 codec).

Chất lượng giọng: không nghe được nên chưa đánh giá. Về số liệu: cả 6 file wav có độ dài hợp lý (3,5–5,3 s), không rỗng/cắt cụt; cần người nghe thử `out/s1..3.wav` (NghiTTS) và `out/b_s*.wav` (ZeroTTS, 48 kHz).

## Server OpenAI-compatible (RTF NghiTTS < 1)
`serve.py` — proxy `POST /v1/audio/speech` → container `wyoming-a`, port **8604**, bind 127.0.0.1.
```bash
docker start wyoming-a            # cần chạy trước
./run-server.sh                   # hoặc: .venv/Scripts/python.exe serve.py --port 8604 --wyoming-port 10300
curl -s localhost:8604/health
printf '{"input":"Chào bạn, Claude đã hoàn thành công việc.","voice":"duy-onyx-moi","response_format":"wav"}' > req.json
curl -s -o hi.wav -X POST localhost:8604/v1/audio/speech -H 'Content-Type: application/json' --data-binary @req.json
```
`voice` nhận tên giọng hoặc slug (`ngoc-huyen-moi`, `duy-onyx-moi`, `thanh-phuong-viettel`); bỏ trống = giọng đầu. Chỉ hỗ trợ `wav`. Trên Windows/Git Bash dùng `--data-binary @file` UTF-8 (đưa tiếng Việt trực tiếp qua `-d` bị hỏng mã hoá). Đã thử: health 200, request thật trả wav (RTF header `X-RTF` ≈ 0,94 cho câu ngắn đầu tiên lúc máy tải nặng), voice sai → 400. Đã tắt server.

## Ứng dụng — dùng với Home Assistant
1. **Assist tiếng Việt hoàn toàn local**: Cài tích hợp *Wyoming Protocol* (Cài đặt → Thiết bị & Dịch vụ → Thêm → Wyoming Protocol), host = IP máy chạy Docker (không dùng `localhost` nếu HA ở máy/VM khác), port `10300`. HA tự nhận cả STT lẫn TTS. Rồi Cài đặt → Trợ lý giọng nói → tạo pipeline: Language = Vietnamese, STT = `wyoming_vietnamese`, TTS = `wyoming_vietnamese` + chọn giọng. Cấu hình nhẹ nhất: `zipformer + nghitts` (compose service `wyoming-a`). Nếu chạy cả HA container cùng máy Windows/Rancher, dùng `host.docker.internal` hoặc mạng docker chung.
2. **Thông báo giọng nói**: automation gọi `tts.speak` / `assist_satellite.announce` tới loa (vd báo "Chào bạn, build đã xong") — RTF 0,4 nên phản hồi gần tức thì với NghiTTS.
3. **Điều khiển nhà bằng giọng**: câu lệnh ngắn ("bật đèn phòng khách") hợp với Zipformer 30M (nhẹ, RTF 0,26); nơi ồn (TV, quạt) thử Gipformer (`STT_ENGINE=gipformer`).
4. **Ngoài HA**: dùng `wyoming_client.py`/`serve.py` làm backend TTS cục bộ cho script/agent (báo tin Claude Code qua `POST /v1/audio/speech` ở cổng 8604) và dịch vụ phiên âm file ghi âm nhỏ.
5. Lưu ý vận hành: đổi `STT_ENGINE`/`TTS_ENGINE`/`TTS_VOICE` cần `docker compose up -d --force-recreate`; ZeroTTS cần CPU AVX2/AVX-512; mạng có SSL inspection cần tải model ngoài container như trên.
