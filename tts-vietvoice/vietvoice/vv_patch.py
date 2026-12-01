"""Thay AudioProcessor.load_audio: máy không có ffmpeg/ffprobe nên pydub.from_file hỏng. Dùng soundfile (wav/flac/ogg/mp3) + resample numpy."""
import io, numpy as np, soundfile as sf
from pathlib import Path
from vietvoicetts.core.audio_processor import AudioProcessor
def _load(path_or_bytes, sample_rate):
    src = path_or_bytes if isinstance(path_or_bytes, str) else io.BytesIO(path_or_bytes)
    x, sr = sf.read(src, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != sample_rate:
        n = int(len(x) * sample_rate / sr)
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    return AudioProcessor.normalize_to_int16(x * 32768.0)
AudioProcessor.load_audio = staticmethod(_load)
