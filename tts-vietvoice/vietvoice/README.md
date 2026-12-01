# VietVoice-TTS (nguyenvulebinh) — demo CPU

Thư viện TTS tiếng Việt (mô hình kiểu F5-TTS/flow-matching, đóng gói ONNX trong `model-bin.pt` 1,4 GB), có giọng theo giới tính/vùng/phong cách/cảm xúc và clone giọng từ audio mẫu.
License: **MIT** (repo). Disclaimer: người dùng tự chịu trách nhiệm nội dung, chỉ clone giọng khi có quyền.

## Cài đặt (chạy lại được)
```
export UV_CACHE_DIR=F:/tmp/viet-voice/.uv-cache HF_HOME=F:/tmp/viet-voice/.hf-cache PIP_CACHE_DIR=F:/tmp/viet-voice/.pip-cache
git clone --depth 1 https://github.com/nguyenvulebinh/VietVoice-TTS repo
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -e "repo[cpu]" psutil fastapi uvicorn imageio-ffmpeg
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cpu   # repo import torch nhưng không khai báo
```
Model tự tải lần đầu vào `cache/` (đã đổi khỏi `~/.cache`). Chạy với `PYTHONUTF8=1` (nếu không Windows lỗi `charmap` khi in tiếng Việt).

## Chạy
- `bench.py` (THREADS, NFE, TAG qua env), `variants.py` (vùng/phong cách/clone), `vv_patch.py` (xem "Vấn đề").
- Server: `bash run-server.sh` -> `http://127.0.0.1:8602` (foreground). `GET /health`, `GET /v1/voices`, `POST /v1/audio/speech` với `{"input", "voice": "female-northern-news"}`; voice = `<gender>-<area>-<group>[-<emotion>]`. Chỉ trả wav 24 kHz. Mặc định NFE=8, 8 luồng.
  Lưu ý khi curl từ Git Bash: dùng `--data-binary @file.json` (gõ tiếng Việt trực tiếp trên dòng lệnh bị hỏng mã hoá).

## Số liệu (i5-1340P, CPU, trong lúc máy còn chạy các demo khác song song nên số có nhiễu)
| cấu hình | nạp model | s1 RTF | s2 RTF | s3 RTF | RAM đỉnh | SR |
|---|---|---|---|---|---|---|
| NFE 32, luồng mặc định | 9,9 s | 53,5 (209 s) | 34,9 (142 s) | 30,1 (132 s) | 4,35 GB | 24 kHz |
| NFE 8, 8 luồng | 6,1 s | 19,4 (76 s) | 8,9 (36 s) | 8,2 (36 s) | 4,35 GB | 24 kHz |
Audio ~3,9–4,4 s mỗi câu. Model trên đĩa 1,44 GB. Biến thể (NFE 8, câu 1): vùng Bắc 33 s, Trung 46 s, Nam 48 s; story 35 s, audiobook 51 s, interview 30 s; clone 61 s (RTF 9–15).
**Kết luận: RTF >> 1 trên CPU này, không dùng được cho báo tin thời gian thực.** Cần GPU hoặc đợi bản lượng tử/ít bước.

## Chất lượng (chưa nghe — cần người nghe thử)
wav ở `out/s1..s3.wav` (NFE 32), `out/s*_nfe8.wav`, `out/variants/*.wav`; độ dài hợp lý, không rỗng. Giảm NFE xuống 8 có thể làm giảm chất lượng.
Các tổ hợp `emotion=happy/sad/angry` + female/news/northern **không có mẫu** trong bộ dữ liệu giọng của model, thư viện rơi về mẫu khác (male/story) và mẫu đó giải mã lỗi trong bản vá của tôi (`Format not recognised`) -> không có wav cảm xúc; chưa kiểm được cảm xúc có tác dụng hay không.

## Ứng dụng gợi ý
1. Sinh offline audiobook/podcast tiếng Việt có chọn giọng vùng miền (chạy qua đêm).
2. Tạo giọng đọc tin tức theo mẫu "news" cho video ngắn, render sẵn.
3. Clone giọng người nhà/nhân viên (có đồng ý) để làm thông báo cố định, render một lần.
4. Nếu có GPU: giọng báo tin thời gian thực.

## Vấn đề gặp và cách xử lý
- Thiếu `torch` trong dependency -> cài bản CPU.
- Máy không có ffmpeg/ffprobe -> pydub hỏng khi đọc mẫu giọng. `vv_patch.py` thay `AudioProcessor.load_audio` bằng soundfile + nội suy numpy (không sửa repo). Mẫu nhúng định dạng lạ vẫn lỗi (xem trên).
- `charmap` encode lỗi -> `PYTHONUTF8=1`.
- Có `ffbin/ffmpeg.exe` (từ imageio-ffmpeg) để convert m4a mẫu sang wav.
