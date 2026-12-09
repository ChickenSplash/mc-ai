"""Tasks: how an episode starts, what earns reward, and when it ends. The network itself only sees
the task's id (spec.TASKS), so one network learns them all.

Rewards work on the mod's raw observations (prev -> obs), so they can be changed at any time
without touching what the network sees, and can be worked out for recorded demonstrations too.
"""

from spec import B_TORCH, NATURAL_BLOCKS, ORE_BLOCKS, ORE_ITEMS, inventory_counts

ORE_VALUE = {"coal": 1, "copper": 1, "iron": 2, "redstone": 2, "lapis": 3, "gold": 3,
             "emerald": 5, "diamond": 10}


class Task:
    name = "idle"
    max_steps = 1000

    def reset_msg(self):
        """Extra fields for the mod's reset message: commands, scenario, kit."""
        return {}

    def reward(self, prev, obs):
        return 0.0

    def done(self, obs):
        return not obs.get("alive")

    def goal(self, obs):
        return None

    def metrics(self, prev, obs, m):
        """Update the per-episode numbers `m` (dict) shown in TensorBoard."""


class StripMine(Task):
    """Strip mining while staying alive. Stages add difficulty; earlier ones will stay in the
    mix so nothing is forgotten. Only stage 1 is built so far.

    1. Tunnel and mine ore underground, no mobs, no lava near the start.
    2. + torches: reward for keeping the light up as it goes.  (not built yet)
    3. + lava and gravel placed near the tunnel.         (not built yet)
    4. + zombies, then skeletons and creepers spawned near it.  (not built yet)
    """

    name = "mine"
    max_steps = 1500  # 5 minutes of game time at 4 ticks a step

    def __init__(self, stage=1):
        self.stage = stage

    def reset_msg(self):
        return {
            "commands": ["gamerule spawn_monsters false"],
            "scenario": {"type": "underground", "y": [-58, -40], "safe": 2},
            "kit": "mine",
            # Mobs and old drops around the new spot only: other bots share the world.
            "after": ["execute at {bot} run kill @e[type=!minecraft:player,distance=..48]"],
        }

    def reward(self, prev, obs):
        if not obs.get("alive"):
            return -20.0
        r = 0.0
        for cat in obs["ev"]["broken"]:
            if cat in ORE_BLOCKS:
                r += ORE_VALUE[ORE_BLOCKS[cat]]
            elif cat in NATURAL_BLOCKS:
                r += 0.05  # placed blocks (cobblestone) earn nothing, so no place-and-break loop
            elif cat == B_TORCH:
                r -= 0.5
        if prev.get("alive"):
            # Picking the drops up.
            before, after = inventory_counts(prev), inventory_counts(obs)
            for item in ORE_ITEMS:
                r += 0.1 * max(0, after.get(item, 0) - before.get(item, 0))
            # Losing health.
            r -= 0.5 * max(0.0, prev["s"]["health"] - obs["s"]["health"])
        return r

    def metrics(self, prev, obs, m):
        ev = obs.get("ev", {})
        for cat in ev.get("broken", []):
            if cat in ORE_BLOCKS:
                m["ores"] = m.get("ores", 0) + 1
                name = "ore_" + ORE_BLOCKS[cat]
                m[name] = m.get(name, 0) + 1
            elif cat in NATURAL_BLOCKS:
                m["blocks"] = m.get("blocks", 0) + 1
        if ev.get("hurt"):
            m["hurt"] = m.get("hurt", 0) + len(ev["hurt"])
        m["died"] = int(not obs.get("alive"))


class Idle(Task):
    """Stand still: what the bot does when told to stop."""


TASK_CLASSES = {"mine": StripMine, "idle": Idle}
