#!/usr/bin/env bash
# Generates the area the bot trains in (radius below, around 0,0) once on the first training
# server with Chunky, then copies that world to the other servers, so every server has the same
# ready-made world and episodes never wait on world generation.
#   server/pregen.sh [radius]      (default 1000, a little more than MC_AI_RADIUS)
# Re-run it to start from a fresh copy after the bot has dug the worlds full of holes.
set -euo pipefail
cd "$(dirname "$0")"
radius=${1:-1000}

docker compose stop
docker compose up -d --wait mc1
rcon() { docker exec mc-ai-1 rcon-cli "$@"; }
since=$(date -u +%Y-%m-%dT%H:%M:%SZ)
rcon chunky world minecraft:overworld
rcon chunky center 0 0
rcon chunky radius "$radius"
rcon chunky start
echo "Generating radius $radius (about $(( (2*radius/16+1)**2 )) chunks)..."
until docker logs --since "$since" mc-ai-1 2>&1 | grep -q "Task finished for minecraft:overworld"; do
  docker logs --since "$since" mc-ai-1 2>&1 | grep -oE "Task running for minecraft:overworld.*" | tail -1 || true
  sleep 30
done
rcon save-all flush
docker compose stop mc1
for d in data{2..16}; do
  mkdir -p "$d"
  rsync -a --delete data1/world/ "$d/world/"
done
echo "Done: the same world is now in every server."
