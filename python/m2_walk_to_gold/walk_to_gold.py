"""Milestone 2 task: walk to a gold block placed `distance` metres away in a random direction."""

import math

import numpy as np
from gymnasium import spaces

from mc_env import MinecraftEnv

FEET_Y = -60  # standing height in the default flat world
REACHED = 1.5  # horizontal metres from the block's centre that count as touching it


class WalkToGold(MinecraftEnv):
    def __init__(self, distance=10.0, max_steps=100, **kw):
        super().__init__(max_steps=max_steps, **kw)
        self.distance = distance
        base = self.observation_space.shape[0]
        # + the target as seen from the bot: ahead, to the right, distance (all ÷ distance)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(base + 3,), dtype=np.float32)
        self.target = (0.0, 0.0)

    def arena(self):
        angle = self.np_random.uniform(0, 2 * math.pi)
        bx = math.floor(0.5 + self.distance * math.cos(angle))
        bz = math.floor(0.5 + self.distance * math.sin(angle))
        self.target = (bx + 0.5, bz + 0.5)
        yaw = float(self.np_random.uniform(-180, 180))
        commands = [
            "fill -16 -60 -16 16 -58 16 air",  # clear the arena, last gold block included
            f"setblock {bx} {FEET_Y} {bz} gold_block",
            "time set noon",
            "weather clear",
        ]
        return [0.5, float(FEET_Y), 0.5, yaw, 0.0], commands

    def dist(self, o):
        x, _, z = o["pos"]
        return math.hypot(self.target[0] - x, self.target[1] - z)

    def reward(self, prev, obs):
        if not obs["alive"]:
            return -1.0
        # Metres gained towards the block, a small cost per step, a bonus for arriving.
        r = self.dist(prev) - self.dist(obs) - 0.01
        if self.dist(obs) < REACHED:
            r += 10.0
        return r

    def done(self, obs):
        return not obs["alive"] or self.dist(obs) < REACHED

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        if term or trunc:
            info["is_success"] = bool(self.raw["alive"] and self.dist(self.raw) < REACHED)
        return obs, r, term, trunc, info

    def display(self):
        d = self.dist(self.raw) if self.raw and self.raw.get("alive") else 0.0
        return f"gold {d:.1f} m · {super().display()}"

    def encode(self, o):
        base = super().encode(o)
        if not o.get("alive"):
            return np.concatenate([base, np.zeros(3, dtype=np.float32)])
        x, _, z = o["pos"]
        dx, dz = self.target[0] - x, self.target[1] - z
        yaw = math.radians(o["yaw"])
        # Minecraft: yaw 0 faces +z, and yaw grows turning right (towards -x).
        ahead = dx * -math.sin(yaw) + dz * math.cos(yaw)
        right = dx * -math.cos(yaw) + dz * -math.sin(yaw)
        extra = np.array([ahead, right, math.hypot(dx, dz)], dtype=np.float32) / self.distance
        return np.concatenate([base, extra])
