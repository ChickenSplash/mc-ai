"""Milestone 1: drive the bot with random actions and print what comes back.

    uv run random_agent.py [--episodes 3] [--steps 100] [--tick-rate 20]
"""

import argparse
import time

from mc_env import MinecraftEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--tick-rate", type=float, default=20)
    ap.add_argument("--frame-skip", type=int, default=4)
    args = ap.parse_args()

    env = MinecraftEnv(frame_skip=args.frame_skip, tick_rate=args.tick_rate, max_steps=args.steps)
    print("observation vector:", env.observation_space.shape, "· actions:", env.action_space)
    try:
        for ep in range(args.episodes):
            obs, info = env.reset()
            raw = info["raw"]
            print(f"\nepisode {raw['episode']} · start {raw['pos']} · tick {raw['tick']}")
            t0 = time.perf_counter()
            for i in range(args.steps):
                obs, r, term, trunc, info = env.step(env.action_space.sample())
                raw = info["raw"]
                if i % 20 == 0:
                    a = info["action"]
                    print(f"  step {raw['step']:3d} tick {raw['tick']} pos {raw['pos']} yaw {raw['yaw']:7.1f} "
                          f"ground {raw['on_ground']!s:5} · fwd {a['forward']:+.0f} strafe {a['strafe']:+.0f} "
                          f"jump {a['jump']!s:5} turn {a['yaw']:+.0f}")
                if term or trunc:
                    break
            dt = time.perf_counter() - t0
            print(f"  done after {i + 1} steps in {dt:.1f}s ({(i + 1) / dt:.0f} steps/s), "
                  f"blocks around: {sum(1 for b in raw['blocks'] if b == 1)} solid of {len(raw['blocks'])}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
