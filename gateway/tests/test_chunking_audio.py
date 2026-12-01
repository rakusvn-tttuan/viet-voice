import struct

import numpy as np
import pytest

from app import audio
from app.chunking import split_sentences


# ---------------------------------------------------------------- chunking
def test_empty():
    assert split_sentences("") == []
    assert split_sentences("   \n ") == []


def test_basic_split_and_merge_short():
    out = split_sentences("Chào bạn. Hôm nay trời rất đẹp và nhiều nắng. Mời bạn đi dạo cùng tôi nhé!")
    assert out[0] == "Chào bạn. Hôm nay trời rất đẹp và nhiều nắng."        # "Chào bạn." ngắn → gộp câu sau
    assert out[1] == "Mời bạn đi dạo cùng tôi nhé!"


def test_decimal_and_abbreviation_not_split():
    out = split_sentences("Chỉ số tăng 12.5 điểm so với phiên trước đó. Ông Nguyễn V. A. đã phát biểu tại TP. Hồ Chí Minh hôm qua.")
    assert len(out) == 2
    assert "12.5" in out[0]
    assert out[1].startswith("Ông Nguyễn V. A.")
    assert "TP. Hồ Chí Minh" in out[1]


def test_long_sentence_cut_at_comma_and_limit():
    text = ", ".join(["đây là một mệnh đề khá dài"] * 15)           # ~ 435 ký tự, không có dấu chấm
    out = split_sentences(text, max_chars=200)
    assert len(out) >= 3
    assert all(len(p) <= 200 for p in out)
    assert " ".join(out).replace(", ", " ").split() == text.replace(", ", " ").split()   # không mất chữ


def test_no_spaces_still_cut():
    out = split_sentences("a" * 450, max_chars=200)
    assert [len(p) for p in out] == [200, 200, 50]


def test_trailing_short_fragment_merged():
    out = split_sentences("Đây là câu thứ nhất khá dài để đứng riêng. Vâng.")
    assert out == ["Đây là câu thứ nhất khá dài để đứng riêng. Vâng."]


def test_newlines_split():
    out = split_sentences("Dòng thứ nhất đủ dài để đứng riêng một mình\nDòng thứ hai cũng đủ dài như vậy đó")
    assert len(out) == 2


# ---------------------------------------------------------------- audio
def test_wav_roundtrip():
    x = (0.5 * np.sin(np.linspace(0, 60, 4410))).astype(np.float32)
    y, sr = audio.decode_wav(audio.encode_wav(x, 22050))
    assert sr == 22050 and len(y) == len(x)
    assert np.max(np.abs(y - x)) < 1e-3


def test_pcm_conversions():
    x = np.array([0.0, 0.5, -0.5, 1.5, -1.5], dtype=np.float32)
    pcm = audio.to_pcm16(x)
    assert len(pcm) == 10
    y = audio.from_pcm16(pcm)
    assert abs(y[1] - 0.5) < 1e-3 and y[3] == pytest.approx(32767 / 32768, abs=1e-4) and y[4] < -0.99   # clip
    assert audio.encode_wav(pcm, 16000) == audio.encode_wav(x, 16000)


def test_stream_header_decodes():
    pcm = audio.to_pcm16(np.full(800, 0.25, dtype=np.float32))
    h = audio.wav_stream_header(16000)
    assert len(h) == 44 and h[:4] == b"RIFF"
    assert struct.unpack("<I", h[40:44])[0] == 0xFFFFFFFF
    y, sr = audio.decode_wav(h + pcm)            # độ dài 0xFFFFFFFF → đọc tới hết body
    assert sr == 16000 and len(y) == 800 and y[0] == pytest.approx(0.25, abs=1e-3)


def _wav(tag: int, bits: int, ch: int, data: bytes, sr: int = 8000, ext: bool = False) -> bytes:
    fmt = struct.pack("<HHIIHH", 0xFFFE if ext else tag, ch, sr, sr * ch * bits // 8, ch * bits // 8, bits)
    if ext:
        fmt += struct.pack("<HHI", 22, bits, 0) + struct.pack("<H", tag) + b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


def test_float32_wav():
    x = np.array([0.1, -0.2, 0.3], dtype="<f4")
    y, sr = audio.decode_wav(_wav(3, 32, 1, x.tobytes()))
    assert sr == 8000 and np.allclose(y, x)


def test_extensible_pcm16_and_stereo_mixdown():
    st = np.array([[1000, 3000], [-1000, -3000]], dtype="<i2")
    y, _ = audio.decode_wav(_wav(1, 16, 2, st.tobytes(), ext=True))
    assert np.allclose(y * 32768, [2000, -2000], atol=1)


def test_pcm24_and_int32():
    v = np.array([1 << 20, -(1 << 20)], dtype=np.int32)
    b24 = b"".join((int(i) & 0xFFFFFF).to_bytes(3, "little") for i in v)
    y, _ = audio.decode_wav(_wav(1, 24, 1, b24))
    assert np.allclose(y, v / 8388608.0)
    y, _ = audio.decode_wav(_wav(1, 32, 1, (v << 8).astype("<i4").tobytes()))
    assert np.allclose(y, (v << 8) / 2147483648.0)


def test_bad_wav():
    with pytest.raises(ValueError):
        audio.decode_wav(b"not a wav at all")


def test_resample_and_normalize():
    x = np.sin(np.linspace(0, 100, 22050)).astype(np.float32)
    y = audio.resample(x, 22050, 16000)
    assert abs(len(y) - 16000) <= 2
    assert audio.resample(x, 22050, 22050) is x or np.array_equal(audio.resample(x, 22050, 22050), x)
    q = audio.peak_normalize(np.array([0.01, -0.02, 0.005], dtype=np.float32), 0.7)
    assert np.max(np.abs(q)) == pytest.approx(0.7, abs=1e-5)
    z = np.zeros(10, dtype=np.float32)
    assert audio.peak_normalize(z) is z                       # im lặng: không chia cho 0
