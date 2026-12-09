"""Sanity check against a server: a hand-written "tunnel forward" bot, printing what it sees.

    uv run check_env.py [--port 5555] [--steps 200] [--tick-rate 20]   (5555 = mc1, localhost:25567)

Prints the block grid at head height (top = ahead, @ = the bot), the reward and events, so you can
check the observation and the rewards match what you see in game.
"""

import argparse

import numpy as np

import spec
from mc_env import MinecraftEnv
from tasks import StripMine

def char(table, cell):
    """unseen ' ', air '.', ore 'o', lava 'L', water '~', torch 'i', anything else '#'."""
    if cell == 0:
        return " "
    name = table.state_name(cell - 1)
    if name.endswith("air"):
        return "."
    if "c:ores" in table.state_tags(cell - 1):
        return "o"
    return {"lava": "L", "water": "~"}.get(name, "i" if "torch" in name else "#")


def show(table, o):
    head = o["blocks"][spec.GRID[0] // 2 + 1]  # one above the feet
    rows = []
    for a in reversed(range(head.shape[0])):  # ahead at the top
        rows.append("".join("@" if (a, b) == (7, 7) else char(table, int(head[a, b])) for b in range(head.shape[1])))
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
    print("inventory:", [(env.table.item_names[s[0]], s[1]) for s in raw["inv"] if s[0]])
    print(show(env.table, obs))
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
            broken = [env.table.state_name(b) for b in ev.get("broken", [])]
            print(f"step {t:4d} r {r:+.2f} total {total:+.2f} mining {env.raw.get('mining', 0):.2f} "
                  f"broken {broken} hurt {ev.get('hurt')} target {env.raw.get('target')}")
        if term or trunc:
            print("episode over:", info.get("metrics"))
            break
    print(show(env.table, obs))
    print("entities:", [env.table.ent_names[e[0]] for e in env.raw.get("ents", [])[:5]])
    env.close()


if __name__ == "__main__":
    main()
