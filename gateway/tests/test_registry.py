import pytest

from app.config import load_registry
from app.errors import GatewayError


def test_alias_fast_picks_lowest_rtf_online(workers):
    reg = load_registry()
    assert reg.resolve("tts-fast", "tts").id == "tts_a"
    assert reg.resolve(None, "tts").id == "tts_a"                 # mặc định = default-tts
    assert reg.resolve("stt-fast", "stt").id == "stt_a"
    assert reg.resolve("stt-accurate", "stt").id == "stt_b"
    assert reg.resolve("tts-quality", "tts").id == "tts_q"


def test_openai_names(workers):
    reg = load_registry()
    assert reg.resolve("tts-1", "tts").id == "tts_a"
    assert reg.resolve("whisper-1", "stt").id == "stt_a"


def test_alias_skips_offline(workers):
    workers.offline.add("tts-a")
    reg = load_registry()
    assert reg.resolve("tts-fast", "tts").id == "tts_b"


def test_explicit_offline_falls_back_to_fastest_realtime(workers):
    workers.offline.add("tts-q")
    reg = load_registry()
    assert reg.resolve("tts_q", "tts").id == "tts_a"              # header X-Engine sẽ báo engine thực chạy


def test_all_offline_returns_requested(workers):
    workers.offline.update({"tts-a", "tts-b", "tts-q", "tts-nc"})
    reg = load_registry()
    assert reg.resolve("tts_q", "tts").id == "tts_q"              # không còn gì: để lời gọi báo lỗi
    with pytest.raises(GatewayError) as e:
        reg.resolve("tts-fast", "tts")
    assert e.value.status == 503


def test_realtime_flag_redirects_slow_engine(workers):
    reg = load_registry()
    assert reg.resolve("tts_q", "tts").id == "tts_q"
    assert reg.resolve("tts_q", "tts", realtime=True).id == "tts_a"


def test_errors(workers):
    reg = load_registry()
    with pytest.raises(GatewayError) as e:
        reg.resolve("nope", "tts")
    assert e.value.status == 404 and e.value.code == "model_not_found"
    with pytest.raises(GatewayError) as e:
        reg.resolve("stt_a", "tts")
    assert e.value.code == "model_kind_mismatch"
    with pytest.raises(GatewayError):
        reg.resolve("stt-fast", "tts")
    assert e.value.body()["error"]["type"] == "invalid_request_error"


def test_commercial_blocks_nc(workers, monkeypatch):
    reg = load_registry()
    assert reg.resolve("tts_nc", "tts").id == "tts_nc"
    monkeypatch.setenv("VV_COMMERCIAL", "1")
    with pytest.raises(GatewayError) as e:
        reg.resolve("tts_nc", "tts")
    assert e.value.status == 403 and e.value.code == "license_blocked"
    assert reg.resolve("tts-batch", "tts").id == "tts_a"          # alias batch: NC bị loại → engine nhanh nhất


def test_stt_health_checks_engine_name(workers, tmp_path):
    reg = load_registry()
    assert reg.health(reg.get("stt_a")) and reg.health(reg.get("stt_b"))


def test_health_cache_and_mark_down(workers):
    reg = load_registry()
    a = reg.get("tts_a")
    n = lambda: len([c for c in workers.router.calls if c.request.url.path == "/health" and c.request.url.host == "tts-a.test"])
    assert reg.health(a) and reg.health(a) and reg.health(a)
    assert n() == 1                                                # cache 2 s
    reg.mark_down(a)
    assert not reg.health(a)                                       # engine vừa lỗi khi gọi → offline một lúc
    assert reg.health(reg.get("tts_b"))


def test_reload_on_mtime_change(workers, tmp_path):
    import os
    from app import config
    r1 = load_registry()
    assert load_registry() is r1
    p = config.REGISTRY_FILE
    p.write_text(p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    os.utime(p, (p.stat().st_atime + 5, p.stat().st_mtime + 5))
    r2 = load_registry()
    assert r2 is not r1 and len(r2.engines) == len(r1.engines)
