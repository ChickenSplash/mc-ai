"""Gymnasium environment for the mc-ai-gym mod: one step = one action, then `frame_skip` ticks."""

import json
import socket

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# Each action is one choice per slot (MultiDiscrete), turned into the mod's action dict.
FORWARD = [-1.0, 0.0, 1.0]
STRAFE = [-1.0, 0.0, 1.0]  # Minecraft: +1 is left
YAW = [-30.0, -10.0, 0.0, 10.0, 30.0]
PITCH = [-10.0, 0.0, 10.0]

BLOCK_CODES = 5  # air, solid, liquid, passable, gold (see the mod's Gym.code)
GRID = (4, 7, 7)  # layers (one below feet .. two above), z, x


class Bridge:
    """Line-delimited JSON over TCP to the mod."""

    def __init__(self, host="127.0.0.1", port=5555, timeout=60.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.file = self.sock.makefile("rw", encoding="utf-8", newline="\n")

    def call(self, msg):
        self.file.write(json.dumps(msg) + "\n")
        self.file.flush()
        line = self.file.readline()
        if not line:
            raise ConnectionError("the mod closed the connection")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply

    def close(self):
        try:
            self.file.write(json.dumps({"cmd": "close"}) + "\n")
            self.file.flush()
        except OSError:
            pass
        self.sock.close()


class MinecraftEnv(gym.Env):
    """The bot in a flat world. Subclass and override `arena`, `reward` and `done` for a task."""

    metadata = {"render_modes": []}

    def __init__(self, port=5555, frame_skip=4, tick_rate=20, max_steps=200):
        self.bridge = Bridge(port=port)
        self.bridge.call({"cmd": "config", "frame_skip": frame_skip, "tick_rate": tick_rate})
        self.max_steps = max_steps
        self.action_space = spaces.MultiDiscrete([len(FORWARD), len(STRAFE), 2, len(YAW), len(PITCH), 2])
        n_grid = int(np.prod(GRID)) * BLOCK_CODES
        # vel(3) + sin/cos yaw(2) + pitch(1) + on_ground(1) + health(1) + food(1) + grid one-hot
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(9 + n_grid,), dtype=np.float32)
        self.raw = None
        self.steps = 0
        self.last_reward = 0.0
        self.episode_return = 0.0

    # Task hooks ----------------------------------------------------------------------------
    def arena(self):
        """Spawn point [x, y, z, yaw, pitch] and setup commands run at every reset."""
        return [0.5, -60.0, 0.5, 0.0, 0.0], ["time set noon", "weather clear"]

    def reward(self, prev, obs):
        return 0.0

    def done(self, obs):
        return not obs["alive"]

    def display(self):
        """Text for the action bar of anyone watching (shown every 5 steps)."""
        return f"reward {self.last_reward:+.2f} · return {self.episode_return:+.2f}"

    # Gymnasium API -------------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        spawn, commands = self.arena()
        self.raw = self.bridge.call({"cmd": "reset", "spawn": spawn, "commands": commands})
        self.steps = 0
        self.last_reward = 0.0
        self.episode_return = 0.0
        return self.encode(self.raw), {"raw": self.raw}

    def step(self, action):
        prev = self.raw
        f, s, jump, yaw, pitch, attack = (int(a) for a in action)
        act = {
            "forward": FORWARD[f], "strafe": STRAFE[s], "jump": bool(jump),
            "yaw": YAW[yaw], "pitch": PITCH[pitch], "attack": bool(attack),
        }
        self.raw = self.bridge.call({"cmd": "step", "action": act, "display": self.display()})
        self.steps += 1
        r = self.reward(prev, self.raw)
        self.last_reward = r
        self.episode_return += r
        terminated = self.done(self.raw)
        truncated = self.steps >= self.max_steps
        return self.encode(self.raw), r, terminated, truncated, {"raw": self.raw, "action": act}

    def close(self):
        self.bridge.close()

    # Helpers -------------------------------------------------------------------------------
    def encode(self, o):
        if not o.get("alive"):
            return np.zeros(self.observation_space.shape, dtype=np.float32)
        yaw = np.radians(o["yaw"])
        head = [*o["vel"], np.sin(yaw), np.cos(yaw), o["pitch"] / 90.0,
                float(o["on_ground"]), o["health"] / 20.0, o["food"] / 20.0]
        grid = np.eye(BLOCK_CODES, dtype=np.float32)[np.asarray(o["blocks"], dtype=np.int64)].ravel()
        return np.concatenate([np.asarray(head, dtype=np.float32), grid])
