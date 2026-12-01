"""Tiện ích âm thanh: WAV (PCM16/24/32/float32/extensible), resample, PCM16."""
from __future__ import annotations

import struct

import numpy as np
import soxr

_STREAM_LEN = 0xFFFFFFFF


def decode_wav(data: bytes) -> tuple[np.ndarray, int]:
    """WAV bytes → (float32 mono [-1, 1], sample_rate). Chấp nhận header streaming (độ dài 0/0xFFFFFFFF)."""
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("không phải file WAV")
    off, fmt, pcm = 12, None, None
    n = len(data)
    while off + 8 <= n:
        cid = data[off:off + 4]
        size = struct.unpack("<I", data[off + 4:off + 8])[0]
        if cid == b"fmt ":
            fmt = struct.unpack("<HHIIHH", data[off + 8:off + 24])
            if fmt[0] == 0xFFFE and size >= 40:      # extensible: format thật nằm ở GUID
                sub = struct.unpack("<H", data[off + 8 + 24:off + 8 + 26])[0]
                fmt = (sub,) + fmt[1:]
        elif cid == b"data":
            if size in (0, _STREAM_LEN) or off + 8 + size > n:
                size = n - off - 8
            pcm = data[off + 8:off + 8 + size]
            break
        off += 8 + size + (size & 1)
    if fmt is None or pcm is None:
        raise ValueError("WAV thiếu fmt/data")
    tag, ch, rate, _, _, bits = fmt
    if tag == 1 and bits == 16:
        x = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
    elif tag == 1 and bits == 8:
        x = (np.frombuffer(pcm, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif tag == 1 and bits == 24:
        b = np.frombuffer(pcm[: len(pcm) // 3 * 3], dtype=np.uint8).reshape(-1, 3)
        v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        v = np.where(v & 0x800000, v - 0x1000000, v)
        x = v.astype(np.float32) / 8388608.0
    elif tag == 1 and bits == 32:
        x = np.frombuffer(pcm[: len(pcm) // 4 * 4], dtype="<i4").astype(np.float32) / 2147483648.0
    elif tag == 3 and bits == 32:
        x = np.frombuffer(pcm[: len(pcm) // 4 * 4], dtype="<f4").astype(np.float32)
    elif tag == 3 and bits == 64:
        x = np.frombuffer(pcm[: len(pcm) // 8 * 8], dtype="<f8").astype(np.float32)
    else:
        raise ValueError(f"WAV không hỗ trợ (format {tag}, {bits} bit)")
    if ch > 1:
        x = x[: len(x) // ch * ch].reshape(-1, ch).mean(axis=1)
    return np.ascontiguousarray(x, dtype=np.float32), int(rate)


def to_pcm16(x: np.ndarray) -> bytes:
    """float32 [-1, 1] → s16le bytes (clip)."""
    return np.clip(np.round(x * 32768.0), -32768, 32767).astype("<i2").tobytes()


def from_pcm16(b: bytes) -> np.ndarray:
    return np.frombuffer(b[: len(b) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0


def _header(sr: int, data_len: int, riff_len: int) -> bytes:
    return (b"RIFF" + struct.pack("<I", riff_len) + b"WAVE" + b"fmt " +
            struct.pack("<IHHIIHH", 16, 1, 1, sr, sr * 2, 2, 16) + b"data" + struct.pack("<I", data_len))


def encode_wav(audio: np.ndarray | bytes, sr: int) -> bytes:
    """float32 hoặc PCM16 bytes → WAV PCM16 mono."""
    pcm = audio if isinstance(audio, (bytes, bytearray)) else to_pcm16(audio)
    pcm = bytes(pcm)
    return _header(sr, len(pcm), 36 + len(pcm)) + pcm


def wav_stream_header(sr: int) -> bytes:
    """Header WAV độ dài 0xFFFFFFFF cho body chunked (theo sau là PCM s16le thô)."""
    return _header(sr, _STREAM_LEN, _STREAM_LEN)


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out or len(x) == 0:
        return x.astype(np.float32, copy=False)
    return soxr.resample(x.astype(np.float32, copy=False), sr_in, sr_out, quality="HQ").astype(np.float32, copy=False)


def peak_normalize(x: np.ndarray, peak: float = 0.7) -> np.ndarray:
    m = float(np.max(np.abs(x))) if len(x) else 0.0
    if m < 1e-6:
        return x
    return (x * (peak / m)).astype(np.float32, copy=False)


def duration_s(pcm: bytes, sr: int) -> float:
    return len(pcm) / 2 / sr if sr else 0.0
