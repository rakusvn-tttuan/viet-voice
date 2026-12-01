# Quy ước chung cho các demo TTS/STT tiếng Việt (đọc trước khi làm)

Mục tiêu: dựng demo chạy được trên máy này cho từng repo, đo số liệu thật, ghi README, gợi ý ứng dụng.
Kết quả của bạn sẽ được tổng hợp lại; một engine TTS nhanh sẽ được dùng làm giọng báo tin cho Claude Code.

## Máy
- Windows 11, Intel i5-1340P (4P+8E, 16 luồng), **không có GPU NVIDIA** → mọi thứ chạy CPU.
- Ổ C gần đầy: **mọi thứ nặng đặt trên F:**. Thư mục gốc: `F:\tmp\viet-voice\`.
- Có sẵn: `uv` 0.12 (không có `python` hệ thống — dùng `uv venv --python 3.11|3.12` / `uv run`), `git`, `gh`, `curl`, `node`, `ffmpeg` (nếu thiếu thì ghi rõ, có thể dùng `uv pip install imageio-ffmpeg`), Docker (Rancher Desktop, WSL2, 16 vCPU, 15.4 GiB).
- Bash tool là Git Bash. `MSYS_NO_PATHCONV=1` khi truyền đường dẫn kiểu `/work` cho docker.

## Biến môi trường bắt buộc (để cache không rơi vào C:)
```
export UV_CACHE_DIR=F:/tmp/viet-voice/.uv-cache
export HF_HOME=F:/tmp/viet-voice/.hf-cache
export TORCH_HOME=F:/tmp/viet-voice/.torch-cache
export PIP_CACHE_DIR=F:/tmp/viet-voice/.pip-cache
```
- PyTorch: luôn cài bản CPU (`--index-url https://download.pytorch.org/whl/cpu` hoặc `[tool.uv.sources]`), đừng kéo bản CUDA vài GB.
- Bỏ qua model > 5 GB; ghi lại là đã bỏ qua và vì sao.

## Mạng (mạng công ty)
- Python/uv trên Windows tới HuggingFace/GitHub: chạy bình thường (đã thử).
- Trong container Docker từng gặp lỗi chứng chỉ self-signed (SSL inspection). Khi đó: tải file trên Windows (`curl -L --ssl-revoke-best-effort -o …`) rồi mount vào container.
- **Không bao giờ tắt kiểm tra TLS** (`verify=False`, `--insecure`, `-k`, `PYTHONHTTPSVERIFY=0`, `--trusted-host` …). Bị FortiGuard chặn (trang 403) → ghi lại, không lách.

## Câu thử chuẩn
TTS dùng đúng 3 câu này (lưu wav `out/s1.wav`, `s2.wav`, `s3.wav`):
1. `Chào bạn, Claude đã hoàn thành công việc. Mời bạn kiểm tra kết quả.`
2. `Hôm nay chỉ số VN-Index tăng 12,5 điểm, thanh khoản đạt hơn 20 nghìn tỷ đồng.`
3. `Tôi vừa chạy xong bản build, có ba test bị lỗi trong module thanh toán, bạn xem giúp nhé.`

STT: lấy ≥ 10 câu tiếng Việt có transcript chuẩn từ một dataset công khai trên HuggingFace (ví dụ `google/fleurs` cấu hình `vi_vn` split test, hoặc VIVOS / Common Voice nếu tải được không cần đăng nhập). Lưu wav 16 kHz mono vào `F:\tmp\viet-voice\stt-testset\` kèm `refs.tsv` (file\ttranscript). Agent STT chuẩn bị bộ này; agent khác chỉ dùng lại nếu đã có.

## Số liệu cần đo
- TTS: thời gian nạp model, thời gian tổng hợp từng câu, độ dài audio, **RTF = thời gian tổng hợp / độ dài audio** (đo sau 1 lần warm-up), RAM đỉnh (ước lượng qua `psutil`), sample rate, dung lượng model trên đĩa.
- STT: thời gian nạp, RTF, **WER** (chuẩn hoá: chữ thường, bỏ dấu câu, dùng `jiwer`), RAM, dung lượng model.
- Ghi luôn số luồng CPU dùng (`torch.set_num_threads`, `OMP_NUM_THREADS`…).

## Server dùng chung cho TTS (chỉ khi RTF CPU < 1.0)
Viết `serve.py` OpenAI-compatible tối thiểu: `POST /v1/audio/speech` nhận JSON `{"input": str, "voice": str?, "response_format": "wav"}` → trả `audio/wav`; `GET /health` → 200. Nạp model một lần khi khởi động. Port do brief riêng chỉ định, bind `127.0.0.1`. Kèm `run-server.sh` (lệnh khởi động đầy đủ, có env ở trên). Thử bằng curl rồi **tắt server trước khi báo cáo** (không để tiến trình chạy nền).

## Đầu ra mỗi demo: `F:\tmp\viet-voice\<demo>\`
- `repo/` (git clone, `--depth 1`), `.venv/` hoặc image Docker, `out/` (wav / transcript), script demo (`demo.py`, `bench.py`…).
- `README.md` **bằng tiếng Việt**: giới thiệu 2–3 dòng, license (ghi rõ nếu cấm thương mại), cài đặt (lệnh chạy lại được), cách chạy demo, bảng số liệu, nhận xét chất lượng (bạn không nghe được — nhận xét dựa trên số liệu/khác biệt rõ như audio rỗng, quá ngắn, lỗi; nói rõ là cần người nghe thử), **ứng dụng gợi ý** (3–5 ý cụ thể), vấn đề gặp phải + cách xử lý.
- Kiểm tra repo/model có thật trước (`gh api repos/<owner>/<repo>`, HF API). Repo không tồn tại / không public → ghi lại, đề xuất repo thay thế gần nhất nếu có, không bịa.

## Quy tắc làm việc
- Ghi đúng các dòng `[phase:investigate:start]`, `[phase:investigate:end]`, `[phase:code:start]`… (`investigate`, `code`, `test`) trong message của bạn khi bắt đầu/kết thúc mỗi pha, mỗi dòng một marker.
- Chỉ làm trong thư mục demo của mình (+ `stt-testset/` nếu là agent STT). Không sửa `~/.claude`, không commit/push, không đăng gì ra ngoài, không ghi journal.
- Lệnh chạy lâu (cài đặt, tải model) chạy nền hoặc timeout dài; đừng chờ vô hạn. Một bước kẹt > 20 phút → dừng bước đó, ghi lại, chuyển tiếp.
- Báo cáo cuối (≤ 40 dòng): repo nào chạy được/không, bảng số liệu, đường dẫn wav/README, server (port, lệnh chạy, RTF) nếu có, khuyến nghị.
