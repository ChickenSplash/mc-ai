# mc-ai

Training one agent to play Minecraft: imitation learning from recorded play, then reinforcement learning, starting with strip mining. Personal project.

```
Minecraft servers (Docker, 26.3 Fabric + mod/)  ⇄  JSON snapshots (TCP, or recorded files)  ⇄  Python (python/)
```

One network does everything: you tell it what to do (`bot mine` in chat), and the order is part of what it sees. No planner and no separate expert models.

## Layout

- `docs/rewards.html`: **every reward and cost per order, and what the bot sees and does**, generated from the code (open it in a browser; `uv run make_docs.py` in `python/` rebuilds it).
- `docs/spec-v2.md`: the spec v2 design in plain words.
- `mod/`: the **mc-ai** Fabric server mod. Build with `mod/build.sh` (javac in Docker against the server's jars, no Gradle). Set up by environment variables (`McAi.java`):
  - `MC_AI_DATA` (default `/mc-ai`, mounted from `recordings/`): feature tables and recordings.
  - `MC_AI_RECORD=true` and `MC_AI_SERVER=<name>`: record every real player, all the time (play servers).
  - `MC_AI_PORT=5555`: lets Python drive Carpet fake players `Bot1`, `Bot2`... in lockstep (training servers; needs Carpet).
  - `Table.java`: the feature table (facts about every block state, item, entity type, effect and menu, from the game's registries and tags), written once per game version.
  - `Observer.java`: the snapshot, the same for a bot and a recorded player. `Inputs.java` and `mixin/`: menu clicks, drops and hand swaps, both ways. `Recorder.java`: recordings. `Bridge.java`: the bot protocol (Javadoc at the top). `Scenario.java`: underground starting spots and kits.
- `server/`: sixteen training servers `mc1` to `mc16` (containers `mc-ai-1` to `mc-ai-16`, game ports 25567 to 25582, bridge 5555 to 5570, worlds in `data1` to `data16`), 8 bots each, 2 CPUs and 2 GB each, bound to 127.0.0.1. `pregen.sh` generates the area the bots use (radius 1000 around 0,0) and copies it to every server.
- `python/` (uv project):
  - `spec.py`: snapshot and action format, and `Table` (feature table to feature rows).
  - `model.py`: the network (looks ids up in the table) and PPO settings. `tasks.py`: per task, how episodes start, the reward (four sources: survival, progress, side effects, guidance) and when they end. `make_docs.py`: writes `docs/rewards.html`.
  - `mc_env.py`: `MultiBotVecEnv` (every bot on every server as one vectorised env) and `MinecraftEnv` (one bot).
  - `bc.py`: behaviour cloning from recordings. `train.py`: RL, learning while playing (docstring). `play.py`: watch a model and give orders. `check_env.py`: a scripted tunnelling bot that prints what it sees.
- `recordings/`: `tables/<hash>.json.gz` (feature tables, written by the servers) and `<server>/<player>/<time>.jsonl.gz` (recorded play).
- `models/agent/`: `bc.zip`, `latest.zip` and checkpoints. `runs/`: TensorBoard logs.

Not in git (`.gitignore`): server data and worlds, the built mod, `recordings/`, `models/` and `runs/`.

## Requirements

- Docker (here Docker Desktop on Linux, VM set to 16 CPUs and 63 GB) and `rsync`.
- [uv](https://docs.astral.sh/uv/) for Python. `python/uv.lock` pins every package (Python 3.14, PyTorch with CUDA, Stable-Baselines3, sb3-contrib).
- An NVIDIA GPU for training. `bc.py` and `play.py` also run on the CPU.
- A plain Minecraft 26.3 client for watching (here the Prism instance `Bot Training 26.3`); the mod is server-only.
- RAM: about 2 GB per training server, about 33 GB for all sixteen.

Known-good versions (2026-12-09): Minecraft 26.3, Fabric loader 0.20.1, Fabric API 0.169.0+26.3, Carpet 26.3+v260915, Chunky 1.5.66, image `itzg/minecraft-server:java25`, JDK image `eclipse-temurin:25-jdk`. The training servers fetch the newest Fabric API, Carpet and Chunky for 26.3 from Modrinth when they start: if a newer one breaks something, pin the versions in `compose.yaml`. Carpet is why the project stays on 26.3: it only has betas for 26.4 so far.

## Set up from scratch

```
cd server && docker compose up -d --wait mc1        # first start downloads Minecraft, Fabric and the mods into server/data1
cd ../mod && ./build.sh                             # builds mod/build/jar/mc-ai-<version>.jar against those jars
cd ../server && ./pregen.sh                         # generates the world (seed mc-ai-strip-mine) and copies it to every server
docker compose up -d --wait                         # all sixteen servers
cd ../python && uv sync                             # Python environment
uv run check_env.py                                 # a scripted bot tunnels on mc1 and prints what it sees
```

## Recording play on a server

Any Fabric 26.3 server with Fabric API can record (no Carpet needed). Here the survival server `~/Games/EEG-Season-8` (`MC_AI_SERVER: survival`) and the creative server `~/Games/EEG-Season-8-Creative` (`creative`) do:

1. Copy `mod/build/jar/mc-ai-<version>.jar` into the server's `data/mods/` (and delete any older `mc-ai-*.jar` there).
2. In its `compose.yaml`: `MC_AI_RECORD: "true"`, `MC_AI_SERVER: <name>`, and the volume `~/Projects/Games/mc-ai/recordings:/mc-ai`.
3. Recreate it (`docker compose up -d --wait`). Recordings appear in `recordings/<name>/<player>/` as people play: a new file per session and every hour.

Every real player is recorded, all the time (a private server, and players are told). A recording is a snapshot plus the player's action every 4 ticks; deaths show as gaps. Lines reach the file every 6 to 23 seconds of play (gzip buffering); if a server crashes, `bc.py` still reads that session's file up to where it stops. `bc.py` learns only from survival and adventure play: creative flying and the creative item menu are things a bot can't do (creative-menu picks aren't even recorded).

## Run

```
cd server && docker compose up -d --wait            # start the training servers (a few minutes)
cd server && docker compose stop                    # stop them (frees about 33 GB of RAM)
cd mod && ./build.sh && cd ../server && docker compose restart   # after changing the mod (copy it to recording servers too)
cd python && uv run bc.py [--server creative] [--player ChickenSplash]   # recordings → models/agent/bc.zip
cd python && uv run train.py --init ../models/agent/bc.zip   # RL from there, 8 bots x 16 servers (later: --resume)
cd python && uv run train.py --resume --servers 15  # the same, leaving mc16 free to watch
cd python && uv run play.py                         # watch on mc16 (localhost:25582); chat "bot mine" / "bot stop"
cd python && uv run tensorboard --logdir ../runs    # graphs on localhost:6006
pkill -INT -f '[t]rain\.py'                          # stop training; it saves latest.zip first
```

Detached training: `setsid nohup uv run python -W ignore train.py --resume > ../runs/train.log 2>&1 < /dev/null &`.

## Notes

- **Feature tables:** each server writes the table for its own game version and mods, named by a hash, and every snapshot and recording names the one it uses. The creative server's table differs from the training servers' (other mods, another Fabric API). That is fine: the network only sees table rows, never raw ids. `bc.py` trains on one table at a time (recordings with another are skipped, with a message).
- **Episodes (mine, stage 1):** a random spot within 900 blocks of 0,0, y -58 to -40, liquids within 2 blocks turned to stone, no hostile mobs, the mining kit, 1500 steps (5 minutes). Rewards: see `docs/rewards.html`.
- **Worlds fill with holes** over time. Re-run `server/pregen.sh` for a fresh copy.
- **Gamerules** are snake_case in 26.x (`gamerule spawn_monsters false`).
- **`pause-when-empty-seconds` must be 0** on training servers (set in `compose.yaml`), or vanilla stops ticking 60 s after the last real player leaves and a connecting agent waits forever.
- **Tick rate:** a `tick_rate` set by the agent goes back to 20 when it disconnects.
- **Speed:** v1 ran at about 920 steps/s with 16 servers x 8 bots and learning while playing. Every server waits for the slowest one each step. v2's smoke test: about 180 steps/s per server.
- **Simulation distance 2** on training servers: enough for the 24 m a bot sees.
- **Stopping training:** `pkill -INT -f '[t]rain\.py'` (the brackets stop the pattern matching your own shell). The final save ignores a second Ctrl+C.
- **GPU memory:** training holds several GB of VRAM, mostly working space for learning batches of 1,024. Halving `batch_size` in `model.py` roughly halves it. TensorBoard's `gpu/` graphs show the GPU's busy %, the whole card's memory (desktop included) and training's own peak; the number of servers barely changes VRAM, only speed.

## Milestones

1. **Done 2026-12-05:** plumbing. Random agent, lockstep confirmed.
2. **Done 2026-12-05:** walk to a gold block with PPO.
3. **2026-12-08:** spec v1: strip mining from 14 minutes of demos, then RL to about 2M steps. Retired for v2 (the models and demos were deleted: v2 can't use them).
4. **In progress (2026-12-09):** spec v2: things described by their properties, menu actions, every player recorded on a play server, and the reward rebuilt as four sources (survival, progress, side effects, guidance) with block placements recorded (mod 0.5.0). Next: collect recordings, behaviour cloning on them, then RL.

## Next batch of changes (agreed 2026-12-09, to do in one go when the play servers are empty)

Found in the first survival recordings. One new mod version plus a spec update; install on survival and creative together with 0.5.0's placement events (they are still on 0.4.1).

- **Bug, fix first:** enchanted books record as blank books (`Observer.stack` reads `ENCHANTMENTS`; books keep theirs in `STORED_ENCHANTMENTS`). Lost for good until fixed.
- **Right-clicking a mob or vehicle** (mounting, boats, carts, shearing, milking, opening a trade) records `use: 0` unless an item is used up: record it as use.
- **Riding:** add riding, the vehicle's type and its speed to the self state (today it's only a mount in the entity list, and `vel` reads ~0 while riding). Covers horses, pigs, striders, camels, happy ghasts, boats, minecarts.
- **Villager trading:** the offers in the open-menu section (costs, result, sold out, locked), profession and level per villager, and a "pick trade N" action (the click on the left list isn't recorded today).
- **Enchanting table:** its three offers (level cost, hinted enchantment) in the menu data, and a "pick option N" action (that click isn't recorded today). Anvil: its XP cost in the menu data.
- **An "enchant books" order:** XP at the enderman farm, then table and anvil. Reward from a value table (Efficiency V, Fortune III, Silk Touch, Protection IV, Mending high; the rest near zero), scored when the table or anvil hands over the result, not for holding a book; XP gained as guidance.
- **`bc.py` data loader:** drop AFK and build-printer frames; drop or repair mislabelled frames in old recordings (a mount appearing with no click: set use on the frame whose crosshair was on it; a riding flag from the entity that moves with the player); extra weight (5 to 10 times, capped) for fight windows: a hostile targeting the player or a creeper's fuse running, a few seconds either side; report how many windows each run uses.
- **Data to record on purpose:** strip mining, fights, enchanting at the enderman farm.

## Ideas not built yet

- **Stage 2, torches:** a small cost per torch placed plus a reward for light. **Stage 3:** lava placed near the tunnel. **Stage 4:** mobs.
- **More metrics:** time on bedrock, torches placed, lava deaths.
- **Recordings in RL:** a cloning loss alongside PPO, so new recordings keep helping.
- **Less VRAM if ever needed:** mixed precision (bf16) and gradient accumulation before any CPU training.
- **Speed:** let each server step at its own pace instead of all waiting for the slowest.
- **A pull towards human play during RL:** a penalty for drifting far from the copied model, once there are hours of recordings.
- **A hard rule for real worlds:** the mod refuses to let a bot break player-made blocks, or anything outside a set area, for when a bot first plays in your own world.

## Outside this folder

Conveniences on this PC; nothing here depends on them.

- The `Bot Training 26.3` Prism instance lists "Bot Training 1" to "Bot Training 16" (`localhost:25567` to `25582`).
- The survival and creative servers (`~/Games/EEG-Season-8`, `~/Games/EEG-Season-8-Creative`) record into `recordings/survival/` and `recordings/creative/` (their `compose.yaml` and `data/mods/`). Recordings live only here: the survival server's restic backup covers its `data/`, not `recordings/`.
- Docker's image cache and uv's package cache: re-downloaded when missing.
- The assistant's notes: `~/.claude/skills/manage-minecraft/SKILL.md` and the `mc-ai` project memory.
