"""Cài đặt LLM: token cho server tương thích OpenAI và cho Anthropic (Claude)."""
import json
import os
import stat

import httpx
import pytest

from app import history, services, settings


async def test_defaults_from_registry(http):
    j = (await http.get("/v1/settings")).json()["llm"]
    assert j["provider"] == "openai" and j["effective"]["model"] == "qwen3-test"
    assert j["openai"]["api_key_set"] is False and j["anthropic"]["effort"] == "low"
    assert j["defaults"]["anthropic_model"] == "claude-opus-5-5"


async def test_openai_key_saved_masked_and_sent(http, workers):
    r = await http.put("/v1/settings", json={"llm": {"openai": {"api_key": "sk-test-1234567890abcd"}}})
    assert r.status_code == 200
    o = r.json()["llm"]["openai"]
    assert o["api_key_set"] and o["api_key_hint"] == "…abcd" and o["api_key_source"] == "settings"
    assert "sk-test-1234567890abcd" not in r.text and "sk-test" not in (await http.get("/v1/settings")).text
    p = history.DATA_DIR / "settings.json"
    if os.name == "posix":
        assert stat.S_IMODE(p.stat().st_mode) == 0o600
    sent = {}

    def chat(req):
        sent["auth"] = req.headers.get("authorization")
        body = "data: " + json.dumps({"choices": [{"delta": {"content": "Chào."}}]}) + "\n\ndata: [DONE]\n\n"
        return httpx.Response(200, content=body.encode())
    workers.router.post("http://llm.test/v1/chat/completions").mock(side_effect=chat)
    assert "".join([d async for d in services.llm_stream([{"role": "user", "content": "hi"}])]) == "Chào."
    assert sent["auth"] == "Bearer sk-test-1234567890abcd"
    # chuỗi rỗng = xoá
    r = await http.put("/v1/settings", json={"llm": {"openai": {"api_key": ""}}})
    assert r.json()["llm"]["openai"]["api_key_set"] is False


async def test_openai_401_is_auth_error(http, workers):
    workers.router.post("http://llm.test/v1/chat/completions").mock(return_value=httpx.Response(401, json={}))
    with pytest.raises(services.GatewayError) as e:
        [d async for d in services.llm_stream([{"role": "user", "content": "hi"}])]
    assert e.value.code == "llm_auth"


async def test_validation(http):
    assert (await http.put("/v1/settings", json={"llm": {"provider": "gemini"}})).status_code == 400
    assert (await http.put("/v1/settings", json={"llm": {"openai": {"base_url": "ftp://x"}}})).status_code == 400
    assert (await http.put("/v1/settings", json={"llm": {"anthropic": {"effort": "huge"}}})).status_code == 400


async def test_audit_records_field_names_only(http):
    await http.put("/v1/settings", json={"llm": {"provider": "anthropic", "anthropic": {"api_key": "sk-ant-secret-xyz9"}}})
    a = (await http.get("/v1/audit?action=settings.update")).json()["data"][0]
    assert "anthropic.api_key" in a["detail"] and "secret" not in a["detail"]


async def test_admin_token_required(http, monkeypatch):
    monkeypatch.setenv("VV_ADMIN_TOKEN", "t0k")
    assert (await http.get("/v1/settings")).status_code == 401
    assert (await http.put("/v1/settings", json={"llm": {"provider": "anthropic"}})).status_code == 401
    assert (await http.get("/v1/settings", headers={"x-admin-token": "t0k"})).status_code == 200


class FakeStream:
    def __init__(self, texts, stop="end_turn"):
        self.texts, self.stop = texts, stop

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    @property
    def text_stream(self):
        async def gen():
            for t in self.texts:
                yield t
        return gen()

    async def get_final_message(self):
        return type("M", (), {"stop_reason": self.stop, "stop_details": None})()


class FakeAnthropic:
    def __init__(self, texts=("Xin ", "chào ", "bạn."), exc=None):
        self.calls, self.texts, self.exc = [], texts, exc
        outer = self

        class Msgs:
            def stream(self, **kw):
                outer.calls.append(kw)
                if outer.exc:
                    raise outer.exc
                return FakeStream(outer.texts)
        self.beta = type("B", (), {"messages": Msgs()})()


async def test_anthropic_provider(http, monkeypatch):
    fake = FakeAnthropic()
    made = {}

    def mk(api_key, auth_token, base_url):
        made.update(api_key=api_key, auth_token=auth_token, base_url=base_url)
        return fake
    monkeypatch.setattr(services, "_anthropic_client", mk)
    r = await http.put("/v1/settings", json={"llm": {"provider": "anthropic", "anthropic": {"api_key": "sk-ant-abcdefgh1234"}}})
    assert r.json()["llm"]["effective"] == {"provider": "anthropic", "model": "claude-opus-5-5", "base_url": "https://api.anthropic.com"}
    msgs = [{"role": "assistant", "content": "lượt cũ"}, {"role": "user", "content": "Chào"}]
    out = "".join([d async for d in services.llm_stream(msgs)])
    assert out == "Xin chào bạn."
    kw = fake.calls[0]
    assert made["api_key"] == "sk-ant-abcdefgh1234"
    assert kw["model"] == "claude-opus-5-5" and kw["system"] == "Trả lời ngắn."      # system từ registry
    assert kw["messages"] == [{"role": "user", "content": "Chào"}]                    # bỏ assistant đứng đầu
    assert kw["max_tokens"] >= 2048 and kw["output_config"] == {"effort": "low"}
    assert kw["fallbacks"] == "default" and kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert "/no_think" not in kw["messages"][-1]["content"]
    # model khác, tắt fallbacks, effort khác; model ghi đè theo phiên (llm_model)
    await http.put("/v1/settings", json={"llm": {"anthropic": {"model": "claude-haiku-5-5", "effort": "medium", "fallbacks": False}}})
    [d async for d in services.llm_stream([{"role": "user", "content": "x"}], model="claude-sonnet-5-5")]
    kw = fake.calls[1]
    assert kw["model"] == "claude-sonnet-5-5" and "fallbacks" not in kw and kw["output_config"] == {"effort": "medium"}
    eng = (await http.get("/v1/engines")).json()["llm"]
    assert eng["provider"] == "anthropic" and eng["model"] == "claude-haiku-5-5" and eng["online"] is True
    # access token (OAuth Bearer) thay cho API key
    r = await http.put("/v1/settings", json={"llm": {"anthropic": {"auth": "access_token", "auth_token": "oat-token-99998888"}}})
    a = r.json()["llm"]["anthropic"]
    assert a["auth"] == "access_token" and a["access_token"]["api_key_hint"] == "…8888" and "oat-token" not in r.text
    [d async for d in services.llm_stream([{"role": "user", "content": "x"}])]
    assert made["auth_token"] == "oat-token-99998888" and made["api_key"] is None
    assert (await http.put("/v1/settings", json={"llm": {"anthropic": {"auth": "cookie"}}})).status_code == 400


async def test_anthropic_connection_error(http, monkeypatch):
    import anthropic
    import httpx2
    fake = FakeAnthropic(exc=anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages")))
    monkeypatch.setattr(services, "_anthropic_client", lambda k, t, b: fake)
    await http.put("/v1/settings", json={"llm": {"provider": "anthropic"}})
    with pytest.raises(services.GatewayError) as e:
        [d async for d in services.llm_stream([{"role": "user", "content": "x"}])]
    assert e.value.status == 503 and e.value.code == "llm_unavailable"


async def test_llm_test_endpoint(http, monkeypatch):
    monkeypatch.setattr(services, "_anthropic_client", lambda k, t, b: FakeAnthropic())
    await http.put("/v1/settings", json={"llm": {"provider": "anthropic"}})
    j = (await http.post("/v1/settings/llm/test")).json()
    assert j["ok"] and j["text"] == "Xin chào bạn." and j["provider"] == "anthropic"


def test_split_system():
    s, m = services._split_system([{"role": "system", "content": "A"}, {"role": "user", "content": "u"},
                                   {"role": "system", "content": "B"}, {"role": "assistant", "content": "a"}])
    assert s == "A\n\nB" and [x["role"] for x in m] == ["user", "assistant"]
    assert settings.llm_config()["anthropic"]["model"] == "claude-opus-5-5"
