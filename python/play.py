"""Run the newest model on one training server at normal speed, and take orders in chat.

    uv run play.py [--model ../models/agent/latest.zip] [--port 5570] [--deterministic]

By default it uses the last training server, mc-ai-16 (bridge 5570): train with `--servers 15` to
leave it free, or stop training. Join localhost:25582 ("Bot Training 16") and type in chat:
    bot mine     strip mine (starts at a fresh underground spot)
    bot stop     stand still
It starts on `mine`, picks up each new save from train.py when it next dies or is reset, and
moves to a fresh spot only when it dies. Ctrl+C to stop.
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from sb3_contrib import RecurrentPPO

import spec
from mc_env import MinecraftEnv
from model import attach_table
from tasks import Idle, StripMine

ROOT = Path(__file__).resolve().parent.parent
ORDERS = {"mine": StripMine, "stop": Idle, "idle": Idle}


def newest(paths):
    found = [p for p in paths if p.exists()]
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path)
    ap.add_argument("--port", type=int, default=5570)
    ap.add_argument("--tick-rate", type=float, default=20)
    ap.add_argument("--deterministic", action="store_true", help="always take the most likely action")
    args = ap.parse_args()
    candidates = [args.model] if args.model else [ROOT / "models" / "agent" / "latest.zip", ROOT / "models" / "agent" / "bc.zip"]

    while not newest(candidates):
        print(f"waiting for {candidates[0]} ...")
        time.sleep(5)

    env = MinecraftEnv(StripMine(), port=args.port, tick_rate=args.tick_rate)
    say = lambda text: env.bridge.call({"cmd": "command", "commands": [f"say {text}"]})
    model, loaded_path, loaded_time = None, None, 0.0

    def load():
        nonlocal model, loaded_path, loaded_time
        path = newest(candidates)
        if path != loaded_path or path.stat().st_mtime != loaded_time:
            model = RecurrentPPO.load(path, device="cpu")
            attach_table(model, env.table)
            loaded_path, loaded_time = path, path.stat().st_mtime
            print(f"loaded {path.name} from {datetime.fromtimestamp(loaded_time):%H:%M:%S} ({model.num_timesteps} RL steps)")

    try:
        load()
        obs, _ = env.reset()
        state, start = None, np.ones((1,), dtype=bool)
        say("Ready. Orders: bot mine · bot stop")
        while True:
            for name, text in env.chat:
                words = text.lower().split()
                if len(words) >= 2 and words[0] == "bot" and words[1] in ORDERS:
                    env.set_task(ORDERS[words[1]]())
                    say(f"OK: {env.task.name}")
                    print(f"{name}: {text}")
            if isinstance(env.task, Idle):
                action = spec.NOOP
            else:
                action, state = model.predict(obs, state=state, episode_start=start, deterministic=args.deterministic)
            start = np.zeros((1,), dtype=bool)
            obs, r, term, trunc, info = env.step(action)
            if term:
                m = info.get("metrics", {})
                print(f"  died after {env.steps} steps · return {env.episode_return:+.1f} · {m}")
                load()
                obs, _ = env.reset()
                state, start = None, np.ones((1,), dtype=bool)
            elif trunc:
                env.reset_time_limit()  # no time limit when watching
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__ == "__main__":
    main()
