"""Bật/tắt container engine qua docker-proxy (giả bằng respx)."""
import json

import httpx
import pytest
import respx

from app import config, containers

REG = """
engines:
- {id: tts_a, kind: tts, name: TTS A, url: "http://tts-a:8601", sample_rate: 22050, stream: sentence, realtime: true, rtf_cpu: 0.4, license: MIT, container: tts-a, tags: [fast, default-tts]}
- {id: tts_c, kind: tts, name: TTS C, url: "http://tts-c:8603", sample_rate: 22050, stream: sentence, realtime: false, rtf_cpu: 3, license: MIT, container: tts-c, tags: []}
- {id: stt_x, kind: stt, name: STT X, url: "http://stt-x:8613", engine: x, worker: wy, stream: none, realtime: true, rtf_cpu: 0.1, license: MIT, container: stt-x, tags: [fast, default-stt]}
llm: {base_url: "http://llm.test/v1", model: "m"}
"""


def ctr(svc, state, status="", deps=""):
    return {"Id": f"{svc}-0123456789abcdef", "Names": [f"/viet-voice-{svc}-1"], "State": state, "Status": status,
            "Labels": {"com.docker.compose.project": "viet-voice", "com.docker.compose.service": svc,
                       "com.docker.compose.depends_on": deps}}


class Docker:
    def __init__(self, router):
        self.state = {"tts-a": "running", "stt-x": "exited", "dep-1": "exited", "gateway": "running"}
        self.posts: list[str] = []
        self.filters = None
        router.get("http://docker.test/containers/json").mock(side_effect=self.list)
        router.get(url__regex=r"http://docker.test/containers/[^/]+/json").mock(
            return_value=httpx.Response(200, json={"State": {"StartedAt": "2026-12-08T01:02:03.123456789Z"}}))
        router.post(url__regex=r"http://docker.test/containers/[^/]+/(start|stop)").mock(side_effect=self.post)
        for h in ("tts-a", "tts-c", "stt-x"):
            router.get(url__regex=rf"http://{h}:\d+/health").mock(side_effect=self.health(h))
        router.get("http://llm.test/v1/models").mock(return_value=httpx.Response(503))

    def health(self, host):
        def f(req):
            if self.state.get(host) != "running":
                raise httpx.ConnectError("down", request=req)
            return httpx.Response(200, json={"status": "ok"})
        return f

    def list(self, req):
        self.filters = json.loads(req.url.params["filters"])
        return httpx.Response(200, json=[
            ctr("tts-a", self.state["tts-a"], "Up 3 hours (healthy)" if self.state["tts-a"] == "running" else "Exited (0)"),
            ctr("stt-x", self.state["stt-x"], "Exited (0)", "dep-1:service_healthy:false"),
            ctr("dep-1", self.state["dep-1"], "Exited (0)"),
            ctr("gateway", self.state["gateway"], "Up (healthy)")])

    def post(self, req):
        svc, action = req.url.path.split("/")[2].split("-0123")[0], req.url.path.rsplit("/", 1)[1]
        self.posts.append(f"{action} {svc}")
        self.state[svc] = "running" if action == "start" else "exited"
        return httpx.Response(204)


@pytest.fixture
def docker(tmp_path, monkeypatch):
    reg = tmp_path / "engines.yaml"
    reg.write_text(REG, encoding="utf-8")
    monkeypatch.setattr(config, "REGISTRY_FILE", reg)
    monkeypatch.setenv("VV_DOCKER_URL", "http://docker.test")
    monkeypatch.delenv("VV_ADMIN_TOKEN", raising=False)
    config.reset_registry_cache()
    containers.invalidate()
    with respx.mock(assert_all_called=False) as router:
        yield Docker(router)
    config.reset_registry_cache()
    containers.invalidate()


@pytest.fixture
async def http(docker):
    from app.main import app
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw.test") as c:
        yield c


async def test_list_allowlist_and_missing(docker):
    s = await containers.list_services()
    assert docker.filters == {"label": ["com.docker.compose.project=viet-voice"]}
    assert set(s) == {"tts-a", "tts-c", "stt-x", "dep-1"}          # không có gateway
    assert s["tts-a"]["health"] == "healthy" and s["tts-a"]["since"] and s["tts-a"]["engine"] is True
    assert s["tts-c"]["exists"] is False and s["dep-1"]["engine"] is False


async def test_snapshot_container_mode(http):
    j = (await http.get("/v1/engines")).json()
    tts = {t["id"]: t for t in j["tts"]}
    assert tts["tts_a"]["startable"] and tts["tts_a"]["managed"] and tts["tts_a"]["container"]["service"] == "tts-a"
    assert tts["tts_c"]["startable"] is False
    assert j["workers"]["wy"]["installed"] is True and j["workers"]["wy"]["managed"] is False
    assert j["containers"]["enabled"] is True and "dep-1" in j["containers"]["services"]


async def test_start_starts_deps_first(http, docker):
    r = await http.post("/v1/engines/wy/start")          # tên worker STT → container stt-x
    assert r.status_code == 200 and r.json()["started"] == ["dep-1", "stt-x"]
    assert docker.posts == ["start dep-1", "start stt-x"]


async def test_stop_engine_by_id(http, docker):
    r = await http.post("/v1/engines/tts_a/stop")
    assert r.json() == {"stopped": ["tts-a"], "container": "tts-a"} and docker.posts == ["stop tts-a"]
    r = await http.post("/v1/engines/tts_a/stop")         # đã tắt: không gọi lại
    assert r.json()["stopped"] == [] and docker.posts == ["stop tts-a"]


async def test_missing_and_not_allowed(http, docker):
    r = await http.post("/v1/engines/tts_c/start")
    assert r.status_code == 409 and "docker compose" in r.json()["error"]["message"]
    r = await http.post("/v1/engines/gateway/start")
    assert r.status_code in (400, 403, 404) and docker.posts == []


async def test_start_stop_all(http, docker):
    r = await http.post("/v1/engines/all/start")
    assert r.json() == {"started": ["dep-1", "stt-x"]}
    r = await http.post("/v1/engines/all/stop")
    assert r.json() == {"stopped": ["dep-1", "stt-x", "tts-a"]} and "stop gateway" not in docker.posts


async def test_admin_token(http, docker, monkeypatch):
    monkeypatch.setenv("VV_ADMIN_TOKEN", "s3cret")
    assert (await http.post("/v1/engines/tts_a/stop")).status_code == 401
    assert (await http.post("/v1/engines/tts_a/stop", headers={"x-admin-token": "sai"})).status_code == 401
    r = await http.post("/v1/engines/tts_a/stop", headers={"authorization": "Bearer s3cret"})
    assert r.status_code == 200 and docker.posts == ["stop tts-a"]
    assert (await http.get("/v1/engines")).json()["admin_token"] is True


async def test_disabled_without_url(monkeypatch):
    monkeypatch.delenv("VV_DOCKER_URL", raising=False)
    assert containers.enabled() is False
