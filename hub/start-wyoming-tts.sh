#!/usr/bin/env bash
# Start container wyoming-a, wait until it is healthy (models loaded), then the OpenAI-compatible proxy on :8604.
docker start wyoming-a >/dev/null
for i in $(seq 1 60); do
  [ "$(docker inspect -f '{{.State.Health.Status}}' wyoming-a 2>/dev/null)" = healthy ] && break
  sleep 2
done
exec "$(dirname "$0")/../wyoming/run-server.sh"
