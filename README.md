# mc-ai

Training one agent to play Minecraft with reinforcement learning, starting with strip mining. Personal project.

```
Minecraft servers (Docker, 26.3 Fabric + Carpet + Chunky + mod/)  ⇄  JSON lines over TCP  ⇄  Python (python/)
```

One network does everything: you tell it what to do (`bot mine` in chat), and the order is part of what it sees. No planner and no separate expert models.

## Layout

- `mod/`: the **mc-ai-gym** Fabric mod. It spawns Carpet fake players `Bot1`, `Bot2`... (8 per training server) and, while an agent is connected, holds the server thread at the end of each tick until the next message arrives, so the game and the agent stay in lockstep. It also records humans playing (`!rec`). Build with `mod/build.sh` (javac in Docker against the server's jars, no Gradle).
  - `Gym.java`: the bridge and the protocol (Javadoc at the top), actions, chest deposit. A bot's death is cancelled and reported, so resets never wait for a respawn.
  - `Observer.java`: what a player sees, the same for the bot and a recorded human.
  - `Vocab.java`: block, item, entity and damage categories.
  - `Recorder.java`: demonstrations. `Scenario.java`: underground starting spots and kits.
- `server/`: sixteen training servers, `mc`, `mc2` to `mc16` (containers `mc-ai`, `mc-ai-2` to `mc-ai-16`): normal worlds with caves, all the same seed, offline mode, bound to 127.0.0.1, 8 bots each (bridge ports 5555, 5557 to 5571; game 25567, 25569 to 25583; 2 CPUs and 2 GB each). There is no separate viewing server: watch (`play.py`) and record (`!rec`) on `mc16` while training leaves it free (`train.py --servers 15`) or isn't running. You join in creative as an operator. `pregen.sh` generates the area the bot uses (radius 1000 around 0,0) and copies it to every server.
- `python/` (uv project):
  - `spec.py`: **the observation and action format (v1, frozen)**. See its docstring.
  - `tasks.py`: per task, how episodes start, the reward and when they end.
  - `mc_env.py`: `MultiBotVecEnv` (every bot on every server as one vectorised env, for training) and `MinecraftEnv` (one bot). `model.py`: the network and PPO settings.
  - `bc.py`: behaviour cloning from your recordings. `train.py`: RL, learning while playing (a player copy of the network drives the bots while a learner copy trains on the last batch; docstring). `play.py`: watch and give orders.
  - `check_env.py`: a scripted tunnelling bot that prints what it sees, to check things work.
  - `m2_walk_to_gold/`: milestone 2, kept for reference. It needs mod 0.1.0, so it no longer runs.
- `demos/`: your recordings, `demos/<task>/<time>-<player>.jsonl.gz`.
- `models/agent/`: `bc.zip`, `latest.zip` and checkpoints. `runs/`: TensorBoard logs and log files.

Not in git (see `.gitignore`): server data and worlds, the built mod, `models/`, `runs/` and `demos/`. They are made by the setup steps below, or are local results and recordings.

## Requirements

- Docker (here Docker Desktop on Linux, VM set to 16 CPUs and 63 GB) and `rsync`.
- [uv](https://docs.astral.sh/uv/) for Python. `python/uv.lock` pins every package (Python 3.14, PyTorch with CUDA, Stable-Baselines3, sb3-contrib).
- An NVIDIA GPU for training. `bc.py` and `play.py` also run on the CPU.
- For watching or recording: a plain Minecraft 26.3 client (here the Prism instance `Bot Training 26.3`); the mods are server-only.
- RAM: about 2 GB per server, so about 33 GB for all sixteen. Training uses about 5.5 GB of VRAM.

Known-good versions (2026-12-09): Minecraft 26.3, Fabric loader 0.20.1, Fabric API 0.169.0+26.3, Carpet 26.3+v260915, Chunky 1.5.66, image `itzg/minecraft-server:java25`, JDK image `eclipse-temurin:25-jdk` for building the mod. The servers fetch the newest Fabric API, Carpet and Chunky for 26.3 from Modrinth when they start: if a newer one ever breaks something, pin those versions in `compose.yaml`.

## Set up from scratch

Everything the project needs is in this folder; the server jars, worlds and Python environment are made by these steps.

```
cd server && docker compose up -d --wait mc        # first start downloads Minecraft, Fabric and the mods into server/data
cd ../mod && ./build.sh                            # builds mod/build/jar/mc-ai-gym-<version>.jar against those jars
cd ../server && ./pregen.sh                        # generates the world (seed mc-ai-strip-mine, radius 1000) and copies it to every server
docker compose up -d --wait                        # all sixteen servers
cd ../python && uv sync                            # Python environment
uv run check_env.py                                # sanity check: a scripted bot tunnels on mc and prints what it sees
```

## Run

```
cd server && docker compose up -d --wait            # start all sixteen servers (takes a few minutes)
cd server && docker compose stop                    # stop them all (frees about 33 GB of RAM)
cd mod && ./build.sh && cd ../server && docker compose restart   # after changing the mod
cd python && uv run bc.py                           # learn from demos/mine → models/agent/bc.zip
cd python && uv run train.py --resume               # carry on RL from models/agent/latest.zip (128 bots)
cd python && uv run train.py --resume --servers 15  # the same, leaving mc16 free to watch or record
cd python && uv run train.py --init ../models/agent/bc.zip   # or start RL afresh from behaviour cloning
cd python && uv run play.py                         # watch on mc16 (localhost:25583); chat "bot mine" / "bot stop"
cd python && uv run tensorboard --logdir ../runs    # graphs on localhost:6006
pkill -INT -f '[t]rain\.py'                         # stop training; it saves latest.zip first
```

To run training detached from the terminal (as it was here): `setsid nohup uv run python -W ignore train.py --resume > ../runs/train.log 2>&1 < /dev/null &`.

### Recording demonstrations

Join `localhost:25583` ("Bot Training 16") while it isn't training (stopped, or `train.py --servers 15`) and isn't running `play.py`, and type in chat. Recording works on any server: the mod is on all of them.

- `!rec mine`: puts you in survival at a random underground spot at y -58 with the mining kit (diamond pickaxe, iron sword, 64 torches, food, cobblestone, shield), then records.
- `!rec stop` saves. `!rec discard` throws it away. Dying saves and ends it.
- `!rec mine here`: records where you are with what you have.

Play the way you want the bot to: tunnel, mine the ores you see, light the way, block lava. Several 10 to 15 minute sessions are better than one long one. The action bar shows `● REC` while it records.

## Observation and actions (spec v1)

- **Sees** an 11×15×15 block grid around it, turned to face where it faces, with block and sky light. Only blocks it could see are filled in: ores behind walls stay hidden, as for a person. It also sees its own state (health, food, air, fire, lava, fall, hurt and by what, attack cooldown, shield, mining progress and more), all 41 inventory slots, the 16 nearest entities within 24 m (type, position, motion, health, line of sight, creeper fuse, bow drawn, whether it is targeting the bot), what is under the crosshair, the order it was given and its previous action.
- **Does** move, strafe, jump, sneak, sprint, turn (yaw and pitch in steps from 1° to 60°), attack and use as click or hold (hold attack mines, hold use raises the shield or eats), hotbar 1 to 9, and "put everything but tools, weapons, torches and food in the chest in view".
- One step is 4 ticks (5 decisions a second), for the bot and in recordings.
- **Frozen**: changing `spec.py` means retraining. It has reserved room (category numbers, task ids, 16 spare `self` values, spare `special` actions) for adding things later without that.

## Notes

- **Episodes (mine, stage 1):** a random spot within 900 blocks of 0,0, y -58 to -40, liquids within 2 blocks turned to stone, no hostile mobs, the mining kit, 1500 steps (5 minutes). Reward: +0.05 per natural block mined, ore by value (coal 1 to diamond 10), +0.1 per ore item picked up, −0.5 per health point lost, −0.5 for breaking a torch, −20 for dying.
- **Worlds fill with holes** over time. Re-run `server/pregen.sh` for a fresh copy.
- **Gamerules** are snake_case in 26.x (`gamerule spawn_monsters false`).
- **`pause-when-empty-seconds` must be 0** (set in `compose.yaml`). Otherwise vanilla stops ticking 60 s after the last real player leaves, because the bot doesn't count, and a connecting agent waits forever.
- **Tick rate:** a `tick_rate` set by the agent goes back to 20 when it disconnects.
- **Speed (2026-12-08):** 1 bot per server: about 81 steps/s per server. 8 servers x 8 bots: about 520 steps/s; with a worker process per server decoding replies in parallel, about 690; with simulation distance 2, about 800 (about 515 with learning pauses). 16 servers x 8 bots with learning while playing: about 920 steps/s, about 80M steps a day, and the bots never wait for learning. Every server waits for the slowest one each step, so the servers run at 50 to 80% of a core.
- **Simulation distance 2** (training servers): each bot keeps 5x5 chunks ticking, enough for the 24 m it sees. Natural mob spawning only happens within about 32 blocks of a bot as a result; later stages spawn mobs on purpose anyway.
- **Stopping training:** `pkill -INT -f '[t]rain\.py'` (it saves `latest.zip`). The brackets stop the pattern matching the shell that runs the command. `uv run` passes the signal on as well, so Python gets it twice; the final save ignores the second.
- **GPU memory:** training holds about 5.5 GB of VRAM, mostly working space for learning batches of 1,024. Halving `batch_size` in `model.py` would roughly halve that.
- **Old flat worlds** from milestones 1 and 2 are in `server/old-flat-worlds/`, and their model in `models/walk_to_gold/` (both safe to delete).

## Milestones

1. **Done 2026-12-05:** plumbing. Random agent, lockstep confirmed.
2. **Done 2026-12-05:** walk to a gold block with PPO (about 87k steps: 11.7 steps an episode).
3. **In progress (from 2026-12-08):** strip mining, one network for every task. Stages: (1) tunnel and mine ore, (2) torches, (3) lava and gravel, (4) zombies, skeletons with the shield, creepers, (5) taking the haul back to a chest. Rare events are placed on purpose so it sees them often, and earlier stages stay in the mix.
4. Later: chopping wood and other tasks on the same network.

## Where it stands (2026-12-09)

- **Demonstrations:** 2 recordings, 14.4 minutes of strip mining (318 steps with lava in view) in `demos/mine/`.
- **Behaviour cloning:** `models/agent/bc.zip`, the best of 2,500 updates (held-out loss lowest at update 900, after which it overfits 14 minutes of data). Matches your actions on held-out play: forward 86%, attack 88%, turning 72% and 63%, the rest 99 to 100%.
- **RL:** stage 1, `models/agent/latest.zip` at **1,960,192 steps** (checkpoints `ppo_*_steps.zip` alongside). Early episodes mined about 30 blocks per 5 minutes against about 240 for a person. Seen in game: it digs down a lot, then wastes time hitting bedrock; it has no fear of lava yet.
- **Speed:** about 920 steps/s with 16 servers x 8 bots (see Notes).

## Ideas not built yet

- **Reward against digging down:** +0.1 per block of new horizontal distance from the start, −0.2 per block below the starting height, −0.002 per step. Only `tasks.py` changes, so `train.py --resume` keeps all progress. The plan was to watch first whether RL fixes it alone.
- **Stage 2, torches:** a small cost per torch placed (−0.1) plus a reward for light: a penalty per step in block light 0, or a bonus when a tunnel cell goes from dark to lit. Reward the light, not the torch.
- **Stage 3, lava:** place lava behind mined blocks, beside ores and under floors; maybe a small penalty for standing next to lava.
- **More metrics:** depth reached, time spent on bedrock, torches placed, lava deaths (in `tasks.py`, without changing the reward).
- **More recordings:** fold new ones into RL (a cloning loss alongside PPO) rather than restarting from `bc.zip`.
- **Speed:** let each server step at its own pace instead of all waiting for the slowest (the main limit now); running the servers outside Docker Desktop's VM might add 10 to 20%.

## Outside this folder

Nothing here depends on these; they are conveniences on this PC.

- The `Bot Training 26.3` Prism instance (plain 26.3; the mods are server-only, so the client needs no Fabric) lists "Bot Training 1" to "Bot Training 16" (`localhost:25567`, `25569` to `25583`). The project stays on 26.3 until Carpet has a 26.4 release (as of 2026-12-09 only 26.4 betas exist).
- Docker's image cache and uv's package cache: re-downloaded when missing.
- The assistant's notes: `~/.claude/skills/manage-minecraft/SKILL.md` and the `mc-ai` project memory.
