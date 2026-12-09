#!/usr/bin/env bash
# Builds the mod with plain javac in Docker, against the server's own jars (Minecraft 26.x ships
# unobfuscated, so no Gradle or Loom). The server must have started once so its jars exist.
#   mod/build.sh [server data folder]   →   mod/build/jar/mc-ai-<version>.jar
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
data=${1:-$here/../server/data1}
data=$(cd "$data" && pwd)
version=$(grep -oP '"version":\s*"\K[^"]+' "$here/fabric.mod.json")
api=$(ls "$data"/mods/fabric-api-*.jar | head -1)
carpet=$(ls "$data"/mods/fabric-carpet-*.jar | head -1)

rm -rf "$here/build"
mkdir -p "$here/build/api" "$here/build/classes" "$here/build/jar"
unzip -qq -j "$api" 'META-INF/jars/fabric-api-base-*.jar' 'META-INF/jars/fabric-lifecycle-events-v1-*.jar' \
  'META-INF/jars/fabric-message-api-v1-*.jar' 'META-INF/jars/fabric-events-interaction-v0-*.jar' 'META-INF/jars/fabric-entity-events-v1-*.jar' -d "$here/build/api"
cp "$carpet" "$here/build/api/"

docker run --rm \
  -v "$here:/mod" -v "$data/versions:/mc/versions:ro" -v "$data/libraries:/mc/libraries:ro" \
  eclipse-temurin:25-jdk sh -euc '
    # Mixin and the installer tools bundle their own old copies of Gson, which would shadow the one the game uses.
    cp=$(find /mc/versions /mc/libraries /mod/build/api -name "*.jar" \
      -not -path "*/sponge-mixin/*" -not -path "*/net/neoforged/*" -not -path "*/net/minecraft/server/*" | tr "\n" ":")
    # Mixin last, for its annotations, so its Gson never comes first.
    cp="$cp$(find /mc/libraries -path "*/sponge-mixin/*" -name "*.jar" | sort | tail -1)"
    javac --release 25 -Xlint:all,-classfile,-processing -Werror -proc:none -cp "$cp" -d /mod/build/classes $(find /mod/src -name "*.java")
    cp /mod/fabric.mod.json /mod/mc-ai.mixins.json /mod/build/classes/
    jar --create --file "/mod/build/jar/mc-ai-'"$version"'.jar" -C /mod/build/classes .
  '
rm -rf "$here/build/api" "$here/build/classes"
# The servers copy /mods into their own mods folder but never delete old versions from it.
for d in "$here"/../server/data*/mods; do
  if [ -d "$d" ]; then find "$d" -name 'mc-ai-*.jar' ! -name "mc-ai-$version.jar" -delete; fi
done
echo "Built $here/build/jar/mc-ai-$version.jar"
