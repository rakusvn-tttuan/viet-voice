# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Local, CPU-only Vietnamese TTS/STT stack (Windows 11 dev box, i5-1340P, no NVIDIA GPU). Three layers:

1. **Engine workers**: one process or container per engine, each a thin HTTP server wrapping an upstream model repo
   (`tts-vieneu/`, `tts-vietvoice/`, `wyoming/`, `stt/` + `hub/stt_serve.py`).
2. **`gateway/`**: FastAPI app on `127.0.0.1:8700`, OpenAI-compatible. Handles routing and fallback, priority queues,
   TTS cache, Vietnamese text normalization, sentence chunking, VAD, the voice library, the worker supervisor, the
   `/events` SSE dashboard, the `WS /v1/realtime` voice agent, and serves `ui/` at `/`.
3. **Clients**: `ui/` (served by the gateway), `mcp/server.py` (a stdio MCP server that only calls the gateway over
   HTTP), OpenAI SDK, hooks.

`hub/` (`node hub/server.mjs`, :8600) is the **old** demo hub and is superseded by the gateway. Leave it alone.
`workers/stt_serve.py` is a copy of `hub/stt_serve.py` that the gateway starts. When you change one, check the other.

Docs (all in Vietnamese; write new docs/READMEs in Vietnamese too):
- `docs/std.md`: the contract for the registry manifest, the worker API, the public API and the realtime protocol.
- `docs/gateway-internals.md`: module ownership and the fixed `app/services.py` signatures.
- `gateway/README_realtime.md`: full realtime event list.
- `INSTALL.md`: new-machine setup.
- `BRIEF-COMMON.md`: conventions for adding or benchmarking an engine demo (standard test sentences, RTF/WER method, the `serve.py` interface, README layout).

## Commands

All Python uses `uv`; there is no system `python`. Always set the caches so nothing lands on C: (the disk is nearly full):

```bash
export VV=F:/tmp/viet-voice
export UV_CACHE_DIR=$VV/.uv-cache HF_HOME=$VV/.hf-cache TORCH_HOME=$VV/.torch-cache PIP_CACHE_DIR=$VV/.pip-cache PYTHONUTF8=1
```

Gateway (Python 3.12):
```bash
cd gateway && uv sync --python 3.12
.venv/Scripts/python.exe -m pytest -q                                   # all tests (no engines needed: respx fakes workers)
.venv/Scripts/python.exe -m pytest -q tests/test_textnorm.py -k decimal # single file / test
.venv/Scripts/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8700
.venv/Scripts/python.exe tests/realtime_e2e.py --url ws://127.0.0.1:8700/v1/realtime --scenario transcription --file 9 --quiet  # needs live gateway + engines
```

MCP: `cd mcp && uv sync && uv run pytest -q`.

Containers (from `containers/`): `docker compose --profile lite|quality|full up -d --build`. After editing `engines.yaml`,
regenerate the compose registry with `bash containers/gen-engines-compose.sh`.

Upstream engine repos are not in git. `./setup-upstream.sh` clones them at the commits pinned in `upstream.tsv`.
Container Dockerfiles also hard-code `REPO_URL`/`REPO_COMMIT`, so update them by hand when `upstream.tsv` changes.

Architecture diagram: edit `docs/architecture.src.html`, then run `node docs/build-architecture.mjs`. It inlines the artifact-layout kit into `docs/architecture.html`.

## Architecture notes that span files

- **`engines.yaml` is the single source of truth** for engines. `app/config.py` reloads it when its mtime changes.
  - Each entry has: `kind`, `url`, `realtime`, `rtf_cpu`, `stream: none|sentence|native`, `license`, `start`/`stop` (bash, cwd = repo root), `container`, and `tags`.
  - STT entries share a worker URL and pick the model with `engine` (`?engine=` on `POST /transcribe`).
  - `workers:` sets the STT worker processes. There are two venvs, `stt/venv-onnx` and `stt/venv-torch`, because their dependencies conflict.
  - `llm:` points to the Ollama endpoint (`:11435`) used by the voice agent.
- **Model resolution** (`Registry.resolve`): aliases `tts-fast` / `tts-quality` / `tts-batch` / `stt-fast` / `stt-accurate`, plus the OpenAI names `tts-1`, `tts-1-hd` and `whisper-1`, are mapped through `tags`. `tts-fast` picks the online `realtime` engine with the lowest `rtf_cpu`. If the chosen engine is offline or fails, the request falls back to the fastest online `realtime` engine of the same kind, and the `X-Engine` header reports which engine actually ran. `VV_COMMERCIAL=1` rejects licenses that contain `NC`.
- **`app/services.py` is the shared core API**. Its signatures are fixed by `docs/gateway-internals.md`:
  - `tts_stream`, `tts_full`, `stt`, `llm_stream` and `job`, used by both `api_openai.py` and `app/realtime/session.py`.
  - Each worker URL has one running slot and a priority heap: realtime > HTTP > batch.
  - TTS runs normalize → split sentences → per sentence, cache hit or worker call → yield chunks. Cancelling must abort the in-flight worker request.
- **TTS text pipeline**:
  - `app/textnorm/vi.py` + `lexicon.tsv` handle numbers (decimal comma), money, dates and English words. Fix pronunciation by adding a `lexicon.tsv` row; an ALL-CAPS key matches case-sensitively.
  - `app/chunking.py` handles splitting, merging and length caps (`VV_MAX_CHARS`, default 200).
  - The cache key is `sha256(engine, voice, speed, normalized sentence)`, stored under `.cache/tts/`.
- **Realtime** (`app/realtime/`): `router.py` (WS) → `session.py` (VAD turns, partial transcripts, agent LLM→TTS per sentence via `sentences.py`, barge-in cancel). `app/vad.py` uses Silero ONNX and falls back to an energy VAD. `main.py` imports the realtime router inside try/except.
- **Supervisor** (`app/admin.py`, ported from `hub/server.mjs`):
  - Starts and stops workers using the `start` commands in `engines.yaml`, and kills them on exit unless `VV_KEEP_WORKERS=1`.
  - Worker logs go to `gateway/logs/`.
  - In containers, `containers/engines.compose.yaml` sets `start/stop: null` and compose manages the processes.
- **Containers**: `containers/common/entry.py` runs the existing worker scripts unchanged. It forces a `0.0.0.0` bind and remaps Wyoming targets to compose service names. Models live in the `models` volume, not in images (unless built with `BAKE_MODELS=1`).
- **Tests**: `gateway/tests/conftest.py` provides a fake registry (`tts_a`, `stt_a`, …) and respx-mocked workers. Its autouse `env` fixture applies only to the core test modules listed in `OWN_MODULES`.

## Constraints

- Several scripts hard-code `F:/tmp/viet-voice`. `INSTALL.md` §1 lists them.
  - Gateway code computes `ROOT` from its own file location. Keep it that way; don't add new hard-coded paths there.
- Install PyTorch only as the CPU build (`--index-url https://download.pytorch.org/whl/cpu`).
- Never disable TLS verification (`verify=False`, `--insecure`, `-k`, `--trusted-host`, …), even though the company network does SSL inspection.
  - For SSL failures inside Docker, download the file on the host and mount it.
  - `containers/local-ca/` is git-ignored and must never be committed.
- Git Bash on Windows: send Vietnamese JSON to curl with `--data-binary @file.json`. When passing `/paths` to docker, use `MSYS_NO_PATHCONV=1`.
- Voice cloning requires explicit consent: `consent=true` in the API, and the MCP `clone_voice` tool refuses anything else. Keep that check.
- Check the license in `engines.yaml` / the engine README before treating an engine as usable commercially. The viet-tts weights are CC-BY-NC.
- Not in git: upstream clones (`**/repo/`), venvs, model files, `*.wav`, logs, `.cache/`.
