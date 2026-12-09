"""Run the latest WalkToGold policy on the viewing server (port 5556) at normal speed, picking up
each new save from train.py at the start of the next episode. Ctrl+C to stop.

    uv run play.py [--model ../models/walk_to_gold/latest.zip] [--port 5556]
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

from stable_baselines3 import PPO

from walk_to_gold import WalkToGold

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "walk_to_gold" / "latest.zip")
    ap.add_argument("--port", type=int, default=5556)
    ap.add_argument("--tick-rate", type=float, default=20)
    args = ap.parse_args()

    while not args.model.exists():
        print(f"waiting for {args.model} ...")
        time.sleep(5)

    env = WalkToGold(port=args.port, tick_rate=args.tick_rate)
    model, loaded = None, 0.0
    try:
        while True:
            mtime = args.model.stat().st_mtime
            if mtime != loaded:
                model = PPO.load(args.model, device="cpu")
                loaded = mtime
                print(f"loaded model from {datetime.fromtimestamp(mtime):%H:%M:%S} "
                      f"({model.num_timesteps} training steps)")
            obs, _ = env.reset()
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, r, term, trunc, info = env.step(action)
                done = term or trunc
            result = "reached" if info.get("is_success") else "missed"
            print(f"  episode: {result} in {env.steps} steps, return {env.episode_return:+.1f}")
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__ == "__main__":
    main()
