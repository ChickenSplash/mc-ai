"""Sanity check against a server: a hand-written "tunnel forward" bot, printing what it sees.

    uv run check_env.py [--port 5555] [--steps 200] [--tick-rate 20]

Prints the block grid at head height (top = ahead, @ = the bot), the reward and events, so you can
check the observation and the rewards match what you see in game.
"""

import argparse

import numpy as np

import spec
from mc_env import MinecraftEnv
from tasks import StripMine

CHARS = {0: " ", 1: ".", 2: "#", 3: "#", 4: "#", 5: "#", 18: "~", 19: "L", 20: "i", 51: "c"}


def show(o):
    head = o["blocks"][spec.GRID[0] // 2 + 1]  # one above the feet
    rows = []
    for a in reversed(range(head.shape[0])):  # ahead at the top
        row = ""
        for b in range(head.shape[1]):
            c = int(head[a, b])
            row += "@" if (a, b) == (7, 7) else ("o" if 10 <= c <= 17 else CHARS.get(c, "?"))
        rows.append(row)
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--tick-rate", type=float, default=20)
    args = ap.parse_args()
    env = MinecraftEnv(StripMine(), port=args.port, tick_rate=args.tick_rate)
    obs, _ = env.reset()
    raw = env.raw
    print("spawned at", raw["pos"], "yaw", raw["yaw"], "facing", raw["facing"])
    print("inventory:", [s for s in raw["inv"] if s[0]])
    print(show(obs))
    # Forward + hold attack, looking at the head-height block ahead; pitch back to level first.
    tunnel = spec.NOOP.copy()
    tunnel[0], tunnel[7] = 2, 2
    total = 0.0
    for t in range(args.steps):
        a = tunnel.copy()
        pitch = env.raw.get("pitch", 0) if env.raw.get("alive") else 0
        a[6] = int(np.abs(np.asarray(spec.TURN) + pitch).argmin())  # turn pitch back towards 0
        obs, r, term, trunc, info = env.step(a)
        total += r
        ev = env.raw.get("ev", {})
        if ev.get("broken") or ev.get("hurt") or t % 50 == 0:
            print(f"step {t:4d} r {r:+.2f} total {total:+.2f} mining {env.raw.get('mining', 0):.2f} "
                  f"broken {ev.get('broken')} hurt {ev.get('hurt')} target {env.raw.get('target')}")
        if term or trunc:
            print("episode over:", info.get("metrics"))
            break
    print(show(obs))
    print("entities:", env.raw.get("ents", [])[:3])
    env.close()


if __name__ == "__main__":
    main()
