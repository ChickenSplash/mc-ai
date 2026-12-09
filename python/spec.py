"""Observation and action spec v1: the one place that turns the mod's JSON into network input.

This is the bot's "body": a trained network depends on every shape and index here, so treat it as
frozen. To add something later without retraining from scratch, use the reserved room: free
category numbers in the vocabularies (see the mod's Vocab.java), unused task ids, the zero padding
at the end of `self` (SELF_USED of SELF_DIM used) and the unused `special` actions. A new input in
reserved room starts at zero, so an already trained network carries on as before and learns to use it.

Observation (a dict of arrays, all float32):
    blocks       (11, 15, 15)  block category per cell, 0 = not visible. Egocentric: axis 0 is
                               height (feet at index 5), axis 1 behind -> ahead (bot at 7),
                               axis 2 left -> right (bot at 7), turned to the nearest cardinal facing.
    light        (2, 11, 15, 15) block light and sky light, 0-1
    self         (64,)         body state, see SELF_* below; padded with zeros
    inv_ids      (41,)         item category: 0-35 main (0-8 hotbar), 36-39 armour feet->head, 40 off hand
    inv          (41, 2)       count / 64, durability left (1 if it has none)
    ent_ids      (16, 2)       nearest entities within 24 m: category, item category (item drops)
    ent          (16, 13)      present, ahead/right/up /24, velocity ahead/right/up, distance /24,
                               health /20, health fraction, line of sight, special (creeper fuse,
                               or drawing a bow / blocking), targeting me
    target_ids   (3,)          crosshair: block category, face (1-6), entity category
    target       (2,)          crosshair distances /5: block, entity
    task         (1,)          what it was told to do (TASKS)
    goal         (4,)          optional target for the task: ahead/right/up /32, valid
    prev_action  (11,)         the previous action's indices
"""

import base64
import math

import numpy as np
from gymnasium import spaces

OBS_VERSION = 1
FRAME_SKIP = 4  # ticks per step; the recorder uses the same

BLOCK_VOCAB, ITEM_VOCAB, ENTITY_VOCAB, DAMAGE_VOCAB, FACE_VOCAB = 64, 128, 64, 8, 8
# Task ids: add new ones, never renumber.
TASKS = {"idle": 0, "mine": 1, "goto": 2, "chop": 3}
TASK_VOCAB = 16

GRID = (11, 15, 15)
N_SLOTS, N_ENTS, ENT_FEATS = 41, 16, 13
SELF_DIM, SELF_USED = 64, 48

# Item categories used by rewards (the mod's Vocab.java has the full list).
ITEM_TORCH, ITEM_COBBLE = 32, 38
ORE_ITEMS = {44: "coal", 45: "raw_iron", 46: "raw_copper", 47: "raw_gold", 48: "redstone",
             49: "lapis", 50: "diamond", 51: "emerald"}
# Block categories.
B_UNKNOWN, B_AIR, B_WATER, B_LAVA, B_TORCH, B_COBBLE = 0, 1, 18, 19, 20, 51
ORE_BLOCKS = {10: "coal", 11: "iron", 12: "copper", 13: "gold", 14: "redstone", 15: "lapis",
              16: "diamond", 17: "emerald"}
NATURAL_BLOCKS = {2, 3, 4, 5, 6, 7, 8, 33, 34, 35, 40, *ORE_BLOCKS}

# Actions: one choice per slot.
MOVE = (-1, 0, 1)                                  # forward: back/none/forward; strafe: +1 is left
TURN = (-60, -25, -10, -4, -1, 0, 1, 4, 10, 25, 60)  # degrees per step, yaw (+ right) and pitch (+ down)
ACTION_NAMES = ("forward", "strafe", "jump", "sneak", "sprint", "yaw", "pitch",
                "attack", "use", "hotbar", "special")
ACTION_NVEC = (3, 3, 2, 2, 2, len(TURN), len(TURN), 3, 3, 10, 8)
NOOP = np.array([1, 1, 0, 0, 0, 5, 5, 0, 0, 0, 0], dtype=np.int64)


def observation_space():
    f = np.float32
    return spaces.Dict({
        "blocks": spaces.Box(0, BLOCK_VOCAB - 1, GRID, f),
        "light": spaces.Box(0, 1, (2, *GRID), f),
        "self": spaces.Box(-np.inf, np.inf, (SELF_DIM,), f),
        "inv_ids": spaces.Box(0, ITEM_VOCAB - 1, (N_SLOTS,), f),
        "inv": spaces.Box(-np.inf, np.inf, (N_SLOTS, 2), f),
        "ent_ids": spaces.Box(0, max(ENTITY_VOCAB, ITEM_VOCAB) - 1, (N_ENTS, 2), f),
        "ent": spaces.Box(-np.inf, np.inf, (N_ENTS, ENT_FEATS), f),
        "target_ids": spaces.Box(0, BLOCK_VOCAB - 1, (3,), f),
        "target": spaces.Box(-np.inf, np.inf, (2,), f),
        "task": spaces.Box(0, TASK_VOCAB - 1, (1,), f),
        "goal": spaces.Box(-np.inf, np.inf, (4,), f),
        "prev_action": spaces.Box(0, max(ACTION_NVEC) - 1, (len(ACTION_NVEC),), f),
    })


def action_space():
    return spaces.MultiDiscrete(ACTION_NVEC)


def empty_obs():
    return {k: np.zeros(s.shape, np.float32) for k, s in observation_space().spaces.items()}


def encode(raw, task="idle", goal=None, prev_action=NOOP):
    """The mod's observation JSON -> the network's input dict."""
    o = empty_obs()
    o["task"][0] = TASKS[task]
    if goal is not None:
        o["goal"][:] = goal
    o["prev_action"][:] = prev_action
    if not raw.get("alive"):
        return o

    g = raw["grid"]
    shape = tuple(g["shape"])
    o["blocks"][:] = np.frombuffer(base64.b64decode(g["blocks"]), np.uint8).reshape(shape)
    light = np.frombuffer(base64.b64decode(g["light"]), np.uint8).reshape(shape)
    o["light"][0] = (light >> 4) / 15.0
    o["light"][1] = (light & 15) / 15.0

    s = raw["s"]
    yaw, pitch = raw["yaw"], raw["pitch"]
    resid = (yaw - raw["facing"] * 90 + 180) % 360 - 180
    t = s["time"] / 24000 * 2 * math.pi
    v = [
        *raw["vel"],
        math.sin(math.radians(yaw)), math.cos(math.radians(yaw)), resid / 45, pitch / 90,
        raw["pos"][1] / 64,
        s["ground"], s["water"], s["lava"], s["fire"],
        s["health"] / 20, s["max_health"] / 20, s["absorption"] / 20,
        s["food"] / 20, s["saturation"] / 20, s["air"] / max(1, s["max_air"]), s["armor"] / 20,
        min(s["fall"], 20) / 10, s["hurt_time"] / 10, math.exp(-s["since_hurt"] / 40),
        s["attack_strength"], s["using"], s["blocking"], s["sneaking"], s["sprinting"],
    ]
    selfv = o["self"]
    selfv[:len(v)] = v
    selfv[27 + s["slot"]] = 1                       # 27-35 selected hotbar slot
    selfv[36], selfv[37] = math.sin(t), math.cos(t)
    selfv[38 + s["last_damage"]] = 1                # 38-45 last damage type
    selfv[46] = raw["mining"]
    selfv[47] = 1                                   # alive
    assert len(v) == 27

    inv = np.asarray(raw["inv"], np.float32)
    o["inv_ids"][:] = inv[:, 0]
    o["inv"][:, 0] = inv[:, 1] / 64
    o["inv"][:, 1] = inv[:, 2]

    for i, e in enumerate(raw["ents"][:N_ENTS]):
        cat, sub, ah, ri, up, va, vr, vu, dist, hp, maxhp, los, special, targeting = e
        o["ent_ids"][i] = (cat, sub)
        o["ent"][i] = (1, ah / 24, ri / 24, up / 24, va, vr, vu, dist / 24, hp / 20,
                       hp / maxhp if maxhp else 0, los, special, targeting)

    bcat, bdist, face, ecat, edist = raw["target"]
    o["target_ids"][:] = (bcat, face, ecat)
    o["target"][:] = (bdist / 5, edist / 5)
    return o


def to_mod(action):
    """Action indices -> the mod's action dict."""
    a = [int(x) for x in action]
    return {
        "forward": MOVE[a[0]], "strafe": MOVE[a[1]], "jump": bool(a[2]), "sneak": bool(a[3]),
        "sprint": bool(a[4]), "yaw": TURN[a[5]], "pitch": TURN[a[6]], "attack": a[7], "use": a[8],
        "hotbar": a[9], "special": a[10],
    }


def from_mod(act):
    """A recorded human action (the mod's format, any turn in degrees) -> action indices."""
    turn = np.asarray(TURN)
    return np.array([
        MOVE.index(int(act["forward"])), MOVE.index(int(act["strafe"])),
        int(act["jump"]), int(act["sneak"]), int(act["sprint"]),
        int(np.abs(turn - act["yaw"]).argmin()), int(np.abs(turn - act["pitch"]).argmin()),
        int(act["attack"]), int(act["use"]), int(act["hotbar"]), int(act["special"]),
    ], dtype=np.int64)


def inventory_counts(raw):
    """{item category: total count} over the 36 main slots."""
    counts = {}
    for cat, n, _ in raw.get("inv", [])[:36]:
        counts[cat] = counts.get(cat, 0) + n
    return counts
