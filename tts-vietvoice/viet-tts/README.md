# viet-tts (dangvansam) — demo CPU

TTS tiếng Việt dựa trên CosyVoice (LLM -> flow matching -> HiFT vocoder), clone giọng bằng audio mẫu, có 23 giọng dựng sẵn và server tương thích OpenAI.
License: code **Apache-2.0**, nhưng **model và audio mẫu là CC BY-NC (cấm thương mại)**. Model ~2,2 GB trên đĩa (`models/`, từ HF `dangvansam/viet-tts`).

## Cài đặt
Repo chỉ hỗ trợ Linux + GPU (Docker cần NVIDIA). Trên máy này:
- Windows native **không chạy được**: `vinorm` (chuẩn hoá văn bản) chỉ có binary Linux -> `WinError 193`.
- Docker: image gốc cần GPU; container bị SSL inspection nên không `pip` được. Cách làm: tải wheel Linux ngay trên Windows rồi mount:
```
uv pip install --target linux-site --python-platform x86_64-manylinux_2_28 --python-version 3.10 --no-deps torch==2.0.1 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cpu
uv pip install --target linux-site --python-platform x86_64-manylinux_2_28 --python-version 3.10 conformer==0.3.2 diffusers==0.27.2 hydra-core==1.3.2 hyperpyyaml==1.2.2 librosa==0.10.2 omegaconf==2.3.0 onnx onnxruntime protobuf pydantic soundfile uvicorn wget fastapi loguru vinorm huggingface-hub==0.24.7 click silero-vad tiktoken openai-whisper psutil "numpy<2" python-multipart pydub "ruamel.yaml<0.18" rich
python -c "from huggingface_hub import snapshot_download; snapshot_download('dangvansam/viet-tts', local_dir='models')"
```
(`linux-site/triton` có thể xoá, không cần.) `.venv/` Windows chỉ dùng để tải model.
Sửa 2 chỗ trong `repo/` cho CPU: `viettts/model.py` bỏ `.half()` khi không có CUDA (LLM + embedding), `viettts/utils/common.py` thêm `.clone()` trong `fade_in_out_audio` (lỗi inference tensor).

## Chạy
- `bash run-docker.sh python bench.py` (VOICE, THREADS qua env), `clone_test.py`.
- Server: `bash run-server.sh` -> `http://127.0.0.1:8603`, foreground, chờ `/health` 200 rồi in `READY`; Ctrl+C hoặc `docker stop viettts-8603` để tắt. Dùng `serve.py` tự viết (server của repo dùng gunicorn + ffmpeg, container không có ffmpeg). `GET /v1/voices`, `POST /v1/audio/speech` `{"input","voice":"quynh","speed":1.0}` (tên giọng hoặc số thứ tự), chỉ trả wav 22,05 kHz.

## Số liệu (docker python:3.10-slim, CPU, 8 luồng, giọng cdteam)
| | giá trị |
|---|---|
| nạp model | 28 s |
| s1 / s2 / s3 | 20,2 s / 27,8 s / 30,9 s cho 3,3 / 4,7 / 4,9 s audio |
| RTF | 6,1 / 5,9 / 6,3 (đo lúc máy rảnh hơn) |
| RAM đỉnh | 4,2 GB |
| SR | 22,05 kHz |
Lúc máy bận (nhiều demo chạy song song) RTF đo lại là 31–36 (clone 128 s cho 3,6 s audio; HTTP 1 câu ngắn 65 s). **RTF >> 1, không realtime trên CPU.**

## Chất lượng (chưa nghe)
`out/s1..s3.wav`, `out/clone_ref.wav` (clone từ mẫu VietVoice `ref_sample.wav`), `out/voice_quynh.wav`: độ dài hợp lý, không rỗng. Cần người nghe đánh giá giọng/ngữ điệu và việc chuẩn hoá số ("12,5", "VN-Index").

## Ứng dụng gợi ý
1. Giọng đọc offline cho video/thuyết minh với nhiều giọng dựng sẵn (chỉ phi thương mại).
2. Clone giọng từ vài giây audio để làm nhân vật cho prototype.
3. Server OpenAI-compatible để thử nghiệm tích hợp (drop-in `/v1/audio/speech`), trên GPU mới đủ nhanh.
4. Nghiên cứu/so sánh với VietVoice, VieNeu.

## Vấn đề và cách xử lý
`vinorm` Linux-only (-> Docker); không pip trong container (-> mount wheel Linux tải từ Windows, không tắt TLS); `ruamel.yaml>=0.18` làm hyperpyyaml lỗi `max_depth` (-> `<0.18`); `.half()` trên CPU; ffmpeg không có trong container (server repo không dùng được).
