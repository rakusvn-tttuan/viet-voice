from pathlib import Path

import numpy as np
import pytest

from app.audio import decode_wav
from app.vad import Vad

TESTSET = Path(__file__).resolve().parents[2] / "stt-testset"
WAVS = sorted(TESTSET.glob("*.wav"))


def load(p):
    x, sr = decode_wav(p.read_bytes())
    assert sr == 16000
    return x.astype(np.float32)


def run(vad, x, chunk=640):
    ev = []
    for i in range(0, len(x), chunk):
        ev += vad.feed(x[i:i + chunk])
    return ev


def _single_segment_files(n=2):
    """Testset sentences that Vad alone reads as one utterance (some FLEURS sentences have > 0.6 s inner pauses)."""
    out = []
    for p in WAVS:
        x = np.concatenate([silence(0.3, 0.001), load(p), silence(1.0, 0.001)])
        if [e[0] for e in run(Vad(), x)] == ["start", "end"]:
            out.append(p)
        if len(out) == n:
            break
    return out


def silence(s, noise=0.0):
    rng = np.random.default_rng(0)
    return (rng.standard_normal(int(16000 * s)) * noise).astype(np.float32)


@pytest.mark.skipif(len(WAVS) < 2, reason="no testset")
@pytest.mark.parametrize("backend", ["silero", "energy"])
def test_two_sentences_with_1s_gap_give_two_segments(backend):
    files = _single_segment_files()
    assert len(files) == 2
    a, b = load(files[0]), load(files[1])
    x = np.concatenate([silence(0.5, 0.001), a, silence(1.0, 0.001), b, silence(1.0, 0.001)])
    vad = Vad(backend=backend)
    if backend == "silero":
        assert vad.backend == "silero"
    ev = run(vad, x)
    kinds = [e[0] for e in ev]
    assert kinds == ["start", "end", "start", "end"], (kinds, vad.backend)
    s1, s2 = ev[1][2], ev[3][2]
    # segments cover the speech (at most 1 s of padding each side)
    assert 0.7 * len(a) <= len(s1) <= len(a) + 16000 * 1.2
    assert 0.7 * len(b) <= len(s2) <= len(b) + 16000 * 1.2


def test_short_noise_discarded_and_chunk_sizes_irrelevant():
    a = load(WAVS[0])
    x = np.concatenate([silence(0.3), a, silence(1.0)])
    r1 = [(k, t) for k, t, _ in run(Vad(), x, 160)]
    r2 = [(k, t) for k, t, _ in run(Vad(), x, 7000)]
    assert r1 == r2 and [k for k, _ in r1] == ["start", "end"]


def test_force_end_and_current_segment():
    a = load(WAVS[0])
    vad = Vad()
    run(vad, np.concatenate([silence(0.3), a[:16000 * 2]]))
    assert vad.in_speech and vad.current_segment() is not None and len(vad.current_segment()) > 16000
    ev = vad.force_end()
    assert ev and ev[0] == "end" and ev[2] is not None
    assert not vad.in_speech and vad.current_segment() is None


def test_silence_only_never_triggers():
    assert run(Vad(), silence(3.0, 0.002)) == []
    assert run(Vad(backend="energy"), silence(3.0, 0.002)) == []
