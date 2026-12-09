"""Snapshot and action spec v3 (docs/spec.md): the one place that turns the mod's JSON into
network input, and network output into the mod's actions.

Blocks, items, entity types, effects and menus arrive as registry ids. `Table` turns the mod's
feature table (facts the game itself holds: hardness, tags, tool speeds, health...) into fixed-size
feature rows, and the network looks ids up in it, so content added by a game update arrives
already described and the network's input never changes shape. Everything here is fixed: change
a shape or an index and trained networks no longer fit. Spare room is reserved in each list.

Observation (a dict of float32 arrays):
    blocks       (11, 15, 15)  block state id + 1, 0 = unseen. Egocentric: axis 0 is height (feet
                               at index 5), axis 1 behind -> ahead (bot at 7), axis 2 left -> right
                               (bot at 7), turned to the nearest cardinal facing.
    light        (2, 11, 15, 15) block light and sky light, 0-1
    self         (96,)         body state (SELF_NAMES), zero padded; riding and the vehicle's velocity
    vehicle_id   (1,)          what it rides: entity type id + 1, 0 none
    dmg          (16,)         the last damage's kind (DAMAGE_FLAGS)
    where        (8,)          name word ids of the dimension and biome
    effect_ids   (8,)          active effects: effect id + 1
    effects      (8, 2)        amplifier, time left
    stack_ids    (96,)         item ids: 0-53 the open menu's slots, 54-94 own 41 slots (main 0-35,
                               armour feet->head, off hand), 95 the cursor
    stacks       (96, 20)      present, count share, durability, enchantment levels (ENCHANTS), others
    menu         (5,)          menu row (0 none, 1 own inventory, 2 a mount's inventory, 3+ menu id),
                               then up to 4 numbers by menu: furnace progress x2, enchanting costs x3,
                               anvil cost, villager level
    enchants     (3, 19)       enchanting table options: present, level cost, hinted enchantment
    trade_ids    (12, 3)       villager trades in list order: item ids of cost A, cost B, result
    trades       (12, 23)      present, the three counts, sold out, uses share, result's enchantments
    ent_ids      (16, 4)       nearest entities within 24 m: type id + 1, held item, dropped item,
                               villager profession + 1
    ent          (16, 17)      present, ahead/right/up, velocity, distance, health, health share,
                               line of sight, special (creeper fuse, bow, shield), targeting me,
                               on fire, baby, dropped count, villager level
    target_ids   (2,)          crosshair: block state id + 1, entity type id + 1
    target       (8,)          crosshair distances, face one-hot
    tools        (9, 3)        per hotbar slot against the crosshair block: break speed, unbreakable, drops
    task         (1,)          what it was told to do (TASKS)
    instruction  (16,)         word ids of a free-text order (reserved, zeros for now)
    goal         (4,)          optional target for the task: ahead/right/up /32, valid
    prev_action  (15,)         the previous action's indices

Recordings from spec v2 (mod 0.4 and 0.5) still encode: what they lack reads as nothing.
"""

import base64
import gzip
import json
import math
import re
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
from gymnasium import spaces

OBS_VERSION = 3
FRAME_SKIP = 4  # ticks per step; the recorder uses the same
TABLES = Path(__file__).resolve().parent.parent / "recordings" / "tables"

# Task ids: add new ones, never renumber.
TASKS = {"idle": 0, "mine": 1, "goto": 2, "chop": 3, "play": 4, "enchant": 5}
TASK_VOCAB = 16

GRID = (11, 15, 15)
N_ENTS, ENT_FEATS = 16, 17
N_TRADES = 12
N_EFFECTS = 8
MENU_SLOTS, OWN_SLOTS = 54, 41
N_STACKS = MENU_SLOTS + OWN_SLOTS + 1
CURSOR = N_STACKS - 1

# Name words: each word of a registry name hashed to one of WORD_VOCAB - 1 ids (0 = padding).
WORD_VOCAB, NAME_WORDS = 4096, 6

# Tags read as on/off flags. Append only: reorder and trained networks no longer fit.
BLOCK_TAGS = [
    "mineable/pickaxe", "mineable/axe", "mineable/shovel", "mineable/hoe",
    "needs_stone_tool", "needs_iron_tool", "needs_diamond_tool",
    "c:ores", "coal_ores", "copper_ores", "iron_ores", "gold_ores", "redstone_ores", "lapis_ores",
    "diamond_ores", "emerald_ores", "base_stone_overworld", "base_stone_nether", "dirt", "sand",
    "logs", "leaves", "planks", "wool", "saplings", "flowers", "crops", "climbable", "fire",
    "campfires", "beds", "doors", "trapdoors", "fences", "walls", "rails", "ice", "snow", "portals",
    "stairs", "slabs", "c:glass_blocks", "c:chests", "c:storage_blocks", "replaceable",
    "wither_immune", "features_cannot_replace", "infiniburn_overworld",
]
ITEM_TAGS = [
    "swords", "pickaxes", "axes", "shovels", "hoes", "c:tools", "logs", "planks", "coals", "arrows",
    "c:ores", "c:raw_materials", "c:gems", "c:ingots", "c:nuggets", "c:dusts", "c:foods", "meat",
    "fishes", "head_armor", "chest_armor", "leg_armor", "foot_armor", "stone_tool_materials",
    "stone_crafting_materials", "beds", "boats", "wool", "saplings", "flowers", "c:seeds",
    "c:potions", "c:dyes", "c:rods", "c:chests", "c:music_discs", "enchantable/weapon",
    "enchantable/mining", "enchantable/armor",
]
ENTITY_TAGS = [
    "undead", "arthropod", "skeletons", "zombies", "raiders", "illager", "aquatic", "c:bosses",
    "c:minecarts", "c:boats", "arrows", "impact_projectiles", "fall_damage_immune",
    "freeze_immune_entity_types", "can_breathe_under_water", "sensitive_to_smite",
    "sensitive_to_impaling", "inverted_healing_and_harm", "ignores_poison_and_regen",
]
TAG_ROOM = {"block": 64, "item": 64, "entity": 32}
# Blocks that hurt on contact, by name word (the game has no tag for them all).
HAZARD_WORDS = {"magma", "cactus", "berry", "wither", "powder", "dripstone", "fire", "campfire"}
# Damage: the type's name or one of its tags.
DAMAGE_FLAGS = [
    "is_fire", "is_projectile", "is_explosion", "is_fall", "is_drowning", "is_freezing",
    "is_lightning", "bypasses_armor", "bypasses_shield", "is_player_attack", "lava", "in_wall",
    "cactus", "starve", "mob_attack", "hot_floor",
]
ENCHANTS = [
    "efficiency", "fortune", "silk_touch", "unbreaking", "mending", "sharpness", "smite",
    "knockback", "fire_aspect", "looting", "protection", "fire_protection", "blast_protection",
    "projectile_protection", "feather_falling", "power",
]
MODES = ["survival", "creative", "adventure", "spectator"]

SELF_DIM = 96
SELF_NAMES = (
    "vel_ahead", "vel_right", "vel_up", "yaw_sin", "yaw_cos", "yaw_resid", "pitch", "height",
    "ground", "water", "eyes_in_water", "lava", "fire", "climbing", "gliding", "flying", "frozen",
    "health", "max_health", "absorption", "food", "saturation", "air", "armor", "fall", "hurt_time",
    "since_hurt", "attack_strength", "using", "blocking", "sneaking", "sprinting", "mining", "alive",
    "xp_level", "raining", "thundering", "temperature", "time_sin", "time_cos",
    *(f"slot{i}" for i in range(9)), *(f"mode_{m}" for m in MODES),
    "riding", "vehicle_ahead", "vehicle_right", "vehicle_up", "xp_progress",
)

# Actions: one choice per part.
MOVE = (-1, 0, 1)                                  # forward: back/none/forward; strafe: +1 is left
TURN = (-60, -25, -10, -4, -1, 0, 1, 4, 10, 25, 60)  # degrees per step, yaw (+ right) and pitch (+ down)
ACTION_NAMES = ("forward", "strafe", "jump", "sneak", "sprint", "yaw", "pitch",
                "attack", "use", "hotbar", "slot", "click", "drop", "special", "button")
# slot: 0 none, 1-54 menu, 55-95 own, 96 outside the window. click: 0 left, 1 right, 2 shift,
# 3-11 swap with hotbar 1-9, 12 swap with off hand, 13 throw one, 14 throw stack.
# special: 0 none, 1 close the menu, 2 swap hands, rest reserved.
# button: 0 none, N + 1 the open menu's choice N (a villager's trade, an enchanting table's option,
# a stonecutter's recipe, a loom's pattern).
BUTTONS = 32
ACTION_NVEC = (3, 3, 2, 2, 2, len(TURN), len(TURN), 3, 3, 10, 1 + N_STACKS, 15, 3, 8, 1 + BUTTONS)
NOOP = np.array([1, 1, 0, 0, 0, 5, 5, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)


def word_ids(name, n=NAME_WORDS):
    """A registry name's words as hashed ids, padded with 0."""
    words = [w for w in re.split(r"[_:/.\-]+", name.lower()) if w][:n]
    ids = [zlib.crc32(w.encode()) % (WORD_VOCAB - 1) + 1 for w in words]
    return ids + [0] * (n - len(ids))


def _flags(tags, wanted, room):
    out = np.zeros(room, np.float32)
    have = set(tags)
    for i, t in enumerate(wanted):
        out[i] = t in have
    return out


def _rgb(col):
    return [(col >> 16 & 255) / 255, (col >> 8 & 255) / 255, (col & 255) / 255]


class Table:
    """The mod's feature table for one game version, as feature rows the network indexes by id.

    blocks  (states + 1, BLOCK_DIM)   row 0 = unseen; row id + 1 = block state id
    items   (items, ITEM_DIM)         by item id (0 = air = empty slot)
    ents    (types + 1, ENT_DIM)      row 0 = none
    effects (effects + 1, EFFECT_DIM) row 0 = none
    *_words the same rows' name word ids; menus and villager professions only have words
            (menus: row 0 none, 1 own inventory, 2 a mount's inventory, then id + 3;
            professions: row 0 none, then by id).
    """

    def __init__(self, t, hash_=""):
        self.hash = hash_
        self.game = t.get("game", "")
        b, s = t["blocks"], t["states"]
        bc, sc = b["cols"], s["cols"]
        self.block_names = b["names"]
        self.state_block = np.asarray(s["block"])
        block_rows = []
        for i, name in enumerate(b["names"]):
            words = set(re.split(r"[_:/]+", name))
            block_rows.append([
                min(math.log1p(bc["resistance"][i]) / 8, 2), bc["friction"][i], bc["speed_factor"][i],
                bc["jump_factor"][i], bc["falls"][i], float(bool(words & HAZARD_WORDS)),
                *_flags(b["tags"][i], BLOCK_TAGS, TAG_ROOM["block"]),
            ])
        block_rows = np.asarray(block_rows, np.float32)
        n = len(s["block"])
        hard = np.asarray(sc["hardness"], np.float32)
        state_rows = np.stack([
            np.asarray(sc[k], np.float32) for k in
            ("air", "full", "collision_height", "opaque", "replaceable", "needs_tool", "signal",
             "block_entity", "water", "lava", "waterlogged")
        ] + [
            np.log1p(np.maximum(hard, 0)) / 4, (hard < 0).astype(np.float32),
            np.asarray(sc["light"], np.float32) / 15, np.asarray(sc["fluid_level"], np.float32) / 8,
            *np.asarray([_rgb(c) for c in sc["map_color"]], np.float32).T,
        ], axis=1)
        feats = np.concatenate([state_rows, block_rows[self.state_block]], axis=1)
        self.blocks = np.concatenate([np.zeros((1, feats.shape[1]), np.float32), feats])
        word_rows = np.asarray([word_ids(nm) for nm in b["names"]], np.int64)
        self.block_words = np.concatenate([np.zeros((1, NAME_WORDS), np.int64), word_rows[self.state_block]])

        it, ic = t["items"], t["items"]["cols"]
        self.item_names = it["names"]
        rows = []
        for i in range(len(it["names"])):
            slot = np.zeros(9, np.float32)
            slot[min(int(ic["equip_slot"][i]), 8)] = 1
            rarity = np.zeros(4, np.float32)
            rarity[min(int(ic["rarity"][i]), 3)] = 1
            tool = np.asarray(it["tool"][i], np.float32).reshape(-1, 2)
            places = int(ic["places"][i])
            rows.append(np.concatenate([
                [ic["max_stack"][i] / 64, math.log1p(ic["max_damage"][i]) / 8, ic["attack_damage"][i] / 10,
                 ic["attack_speed"][i] / 4, ic["blocks_attacks"][i], ic["weapon"][i], ic["tool"][i],
                 ic["nutrition"][i] / 20, ic["saturation"][i] / 20, ic["consume_seconds"][i] / 4,
                 ic["armor"][i] / 20, ic["toughness"][i] / 10, ic["knockback_resistance"][i], float(places >= 0)],
                slot, rarity, np.log1p(tool[:, 0]) / 3, tool[:, 1],
                _flags(it["tags"][i], ITEM_TAGS, TAG_ROOM["item"]),
                self.blocks[places + 1] if places >= 0 else np.zeros(self.blocks.shape[1], np.float32),
            ]))
        self.items = np.asarray(rows, np.float32)
        self.item_words = np.asarray([word_ids(nm) for nm in it["names"]], np.int64)

        e, ec = t["entities"], t["entities"]["cols"]
        rows = []
        for i in range(len(e["names"])):
            cat = np.zeros(10, np.float32)
            cat[min(int(ec["category"][i]), 9)] = 1
            rows.append(np.concatenate([
                cat, [ec["width"][i] / 2, ec["height"][i] / 2, ec["fire_immune"][i],
                      math.log1p(ec["max_health"][i]) / 5, ec["attack_damage"][i] / 10,
                      ec["movement_speed"][i] * 5, ec["armor"][i] / 20, ec["follow_range"][i] / 48],
                _flags(e["tags"][i], ENTITY_TAGS, TAG_ROOM["entity"]),
            ]))
        rows = np.asarray(rows, np.float32)
        self.ents = np.concatenate([np.zeros((1, rows.shape[1]), np.float32), rows])
        self.ent_names = e["names"]
        self.ent_words = np.asarray([[0] * NAME_WORDS] + [word_ids(nm) for nm in e["names"]], np.int64)

        f, fc = t["effects"], t["effects"]["cols"]
        rows = [[*np.eye(3)[min(int(fc["category"][i]), 2)], *_rgb(fc["color"][i])] for i in range(len(f["names"]))]
        rows = np.asarray(rows, np.float32)
        self.effects = np.concatenate([np.zeros((1, rows.shape[1]), np.float32), rows])
        self.effect_words = np.asarray([[0] * NAME_WORDS] + [word_ids(nm) for nm in f["names"]], np.int64)

        self.effect_names = f["names"]
        self.menu_names = t["menus"]["names"]
        self.profession_names = t.get("professions", {}).get("names", [])
        self.menu_words = np.asarray([[0] * NAME_WORDS, word_ids("inventory"), word_ids("mount_inventory")]
                                     + [word_ids(nm) for nm in t["menus"]["names"]], np.int64)
        self.profession_words = np.asarray([[0] * NAME_WORDS] + [word_ids(nm) for nm in
                                            t.get("professions", {}).get("names", [])], np.int64)

        assert self.blocks.shape[1] == BLOCK_DIM and self.items.shape[1] == ITEM_DIM
        assert self.ents.shape[1] == ENT_DIM and self.effects.shape[1] == EFFECT_DIM
        # For rewards: which block states and items are what.
        self.block_tags = [set(x) for x in b["tags"]]
        self.item_tags = [set(x) for x in it["tags"]]
        self.state_block_entity = np.asarray(sc["block_entity"], bool)
        self.state_air = np.asarray(sc["air"], bool)
        self.state_fluid = (np.asarray(sc["water"], bool) | np.asarray(sc["lava"], bool)) & ~np.asarray(sc["waterlogged"], bool)

    @staticmethod
    @lru_cache(maxsize=4)
    def load(hash_):
        path = TABLES / f"{hash_}.json.gz"
        if not path.exists():
            raise FileNotFoundError(f"feature table {path} missing: the mod writes it when the server starts")
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return Table(json.load(f), hash_)

    def state_keys(self):
        """Each block state as (block name, its place among that block's states): the same in any
        table of the same game version, whatever ids mods shift it to."""
        seen, keys = {}, []
        for blk in self.state_block:
            name = self.block_names[blk]
            keys.append((name, seen.get(name, 0)))
            seen[name] = seen.get(name, 0) + 1
        return keys

    def state_name(self, state_id):
        return self.block_names[self.state_block[state_id]]

    def state_tags(self, state_id):
        return self.block_tags[self.state_block[state_id]]


BLOCK_DIM = 18 + 6 + TAG_ROOM["block"]
ITEM_DIM = 14 + 9 + 4 + 12 * 2 + TAG_ROOM["item"] + BLOCK_DIM
ENT_DIM = 10 + 8 + TAG_ROOM["entity"]
EFFECT_DIM = 6
STACK_FEATS = 3 + len(ENCHANTS) + 1
ENCH_FEATS = 2 + len(ENCHANTS) + 1
TRADE_FEATS = 6 + len(ENCHANTS) + 1


def observation_space():
    f, big = np.float32, np.inf
    box = lambda shape, lo=-big: spaces.Box(lo, big, shape, f)
    return spaces.Dict({
        "blocks": box(GRID, 0), "light": spaces.Box(0, 1, (2, *GRID), f),
        "self": box((SELF_DIM,)), "dmg": box((len(DAMAGE_FLAGS),)), "where": box((8,), 0),
        "effect_ids": box((N_EFFECTS,), 0), "effects": box((N_EFFECTS, 2)),
        "stack_ids": box((N_STACKS,), 0), "stacks": box((N_STACKS, STACK_FEATS)), "menu": box((5,)),
        "enchants": box((3, ENCH_FEATS)), "trade_ids": box((N_TRADES, 3), 0), "trades": box((N_TRADES, TRADE_FEATS)),
        "vehicle_id": box((1,), 0), "ent_ids": box((N_ENTS, 4), 0), "ent": box((N_ENTS, ENT_FEATS)),
        "target_ids": box((2,), 0), "target": box((8,)), "tools": box((9, 3)),
        "task": box((1,), 0), "instruction": box((16,), 0), "goal": box((4,)),
        "prev_action": box((len(ACTION_NVEC),), 0),
    })


def action_space():
    return spaces.MultiDiscrete(ACTION_NVEC)


def empty_obs():
    return {k: np.zeros(s.shape, np.float32) for k, s in observation_space().spaces.items()}


def _enchants(out, enchantments):
    """{name: level} into len(ENCHANTS) + 1 numbers: the known ones by level, the others counted."""
    for name, level in enchantments.items():
        if name in ENCHANTS:
            out[ENCHANTS.index(name)] = level / 5
        elif name:
            out[len(ENCHANTS)] += 1


def _stack(o, i, st):
    """One item stack [id, count, durability, {enchantments}] into stack slot i."""
    o["stack_ids"][i] = st[0]
    if not st[0]:
        return
    row = o["stacks"][i]
    row[0], row[1], row[2] = 1, st[1] / 64, st[2]
    if len(st) > 3:
        _enchants(row[3:], st[3])


def encode(raw, task="idle", goal=None, prev_action=NOOP):
    """The mod's snapshot JSON -> the network's input dict."""
    o = empty_obs()
    o["task"][0] = TASKS[task]
    if goal is not None:
        o["goal"][:] = goal
    o["prev_action"][:] = prev_action
    if not raw or not raw.get("alive"):
        return o

    g = raw["grid"]
    shape = tuple(g["shape"])
    o["blocks"][:] = np.frombuffer(base64.b64decode(g["blocks"]), "<u2").reshape(shape)
    light = np.frombuffer(base64.b64decode(g["light"]), np.uint8).reshape(shape)
    o["light"][0] = (light >> 4) / 15.0
    o["light"][1] = (light & 15) / 15.0

    s = raw["s"]
    yaw, pitch = raw["yaw"], raw["pitch"]
    resid = (yaw - raw["facing"] * 90 + 180) % 360 - 180
    t = s["time"] / 24000 * 2 * math.pi
    v = [
        *raw["vel"], math.sin(math.radians(yaw)), math.cos(math.radians(yaw)), resid / 45, pitch / 90,
        raw["pos"][1] / 64, s["ground"], s["water"], s["eyes_in_water"], s["lava"], s["fire"],
        s["climbing"], s["gliding"], s["flying"], s["frozen"],
        s["health"] / 20, s["max_health"] / 20, s["absorption"] / 20, s["food"] / 20, s["saturation"] / 20,
        s["air"] / max(1, s["max_air"]), s["armor"] / 20, min(s["fall"], 20) / 10, s["hurt_time"] / 10,
        math.exp(-s["since_hurt"] / 40), s["attack_strength"], s["using"], s["blocking"], s["sneaking"],
        s["sprinting"], raw["mining"], 1, min(s["xp_level"], 30) / 30, s["raining"], s["thundering"],
        s["temperature"] / 2, math.sin(t), math.cos(t),
    ]
    slot = [0.0] * 9
    slot[s["slot"]] = 1
    mode = [float(s["mode"] == m) for m in MODES]
    vehicle = raw.get("vehicle")
    riding = [float(s.get("riding", vehicle is not None)), *(vehicle[1:4] if vehicle else (0, 0, 0)),
              s.get("xp_progress", 0)]
    v = v + slot + mode + riding
    assert len(v) == len(SELF_NAMES)
    o["self"][:len(v)] = v

    dmg = set(raw.get("dmg", []))
    o["dmg"][:] = [f in dmg for f in DAMAGE_FLAGS]
    o["where"][:] = word_ids(s["dimension"], 2) + word_ids(s["biome"], 6)
    for i, (eff, amp, secs) in enumerate(raw.get("effects", [])[:N_EFFECTS]):
        o["effect_ids"][i] = eff + 1
        o["effects"][i] = (amp / 4, 1.0 if secs < 0 else min(math.log1p(secs) / 8, 1.0))

    menu = raw["menu"]
    for i, st in enumerate(menu["slots"][:MENU_SLOTS]):
        _stack(o, i, st)
    for i, st in enumerate(raw["inv"][:OWN_SLOTS]):
        _stack(o, MENU_SLOTS + i, st)
    _stack(o, CURSOR, raw["cursor"])
    o["menu"][0] = {-1: 1, -2: 2}.get(menu["type"], menu["type"] + 3)
    data = menu["data"][:4]
    o["menu"][1:1 + len(data)] = data
    for i, (cost, name, level) in enumerate(menu.get("enchants", [])[:3]):
        if cost > 0:
            row = o["enchants"][i]
            row[0], row[1] = 1, cost / 30
            if name:
                _enchants(row[2:], {name: level})
    for i, (a, b, result, sold_out, uses, max_uses) in enumerate(menu.get("trades", [])[:N_TRADES]):
        o["trade_ids"][i] = (a[0], b[0], result[0])
        row = o["trades"][i]
        row[:6] = (1, a[1] / 64, b[1] / 64, result[1] / 64, sold_out, uses / max(1, max_uses))
        if len(result) > 3:
            _enchants(row[6:], result[3])
    if vehicle:
        o["vehicle_id"][0] = vehicle[0] + 1

    for i, e in enumerate(raw["ents"][:N_ENTS]):
        typ, held, dropped, count, ah, ri, up, va, vr, vu, dist, hp, maxhp, los, special, targeting, fire, baby = e[:18]
        profession, vlevel = e[18:20] if len(e) >= 20 else (0, 0)
        o["ent_ids"][i] = (typ + 1, held, dropped, profession)
        o["ent"][i] = (1, ah / 24, ri / 24, up / 24, va, vr, vu, dist / 24, hp / 20, hp / maxhp if maxhp else 0,
                       los, special, targeting, fire, baby, count / 64, vlevel / 5)

    bstate, bdist, face, etype, edist = raw["target"]
    o["target_ids"][:] = (bstate, etype)
    o["target"][0], o["target"][1] = bdist / 5, edist / 5
    if face:
        o["target"][1 + face] = 1
    for i, (ticks, drops) in enumerate(raw.get("tools", [])[:9]):
        o["tools"][i] = (0 if ticks < 0 else 1 / max(ticks, 1), float(ticks < 0), drops)
    return o


class Remap:
    """Turns encoded observations made with one feature table into another table's ids, matching
    everything by name, so recordings from different tables (another server's mods, a mod update)
    can train together. Anything the target table doesn't have becomes 0 (unseen, empty, none),
    and `missing` counts what that happened to.
    """

    def __init__(self, src, dst):
        def by_name(src_names, dst_names, offset):
            index = {n: i for i, n in enumerate(dst_names)}
            out = np.zeros(len(src_names) + offset, np.int64)
            for i, n in enumerate(src_names):
                j = index.get(n)
                out[i + offset] = 0 if j is None else j + offset
            return out, [n for n in src_names if n not in index]

        keys = {k: i for i, k in enumerate(dst.state_keys())}
        self.states = np.zeros(len(src.state_block) + 1, np.int64)
        missing = set()
        for i, k in enumerate(src.state_keys()):
            j = keys.get(k)
            self.states[i + 1] = 0 if j is None else j + 1
            if j is None:
                missing.add(k[0])
        self.items, m_items = by_name(src.item_names, dst.item_names, 0)
        self.ents, m_ents = by_name(src.ent_names, dst.ent_names, 1)
        self.effects, _ = by_name(src.effect_names, dst.effect_names, 1)
        self.profs, _ = by_name(src.profession_names, dst.profession_names, 1)
        menus, _ = by_name(src.menu_names, dst.menu_names, 1)  # id + 1, 0 missing
        # Menu rows: 0 none, 1 own inventory, 2 mount, then id + 3.
        self.menus = np.concatenate([[0, 1, 2], np.where(menus[1:] == 0, 0, menus[1:] + 2)])
        self.missing = {"blocks": sorted(missing), "items": m_items, "entities": m_ents}

    def __call__(self, o):
        """Remaps a dict of (stacked) observation arrays in place."""
        look = lambda table, a: table[np.clip(a.astype(np.int64), 0, len(table) - 1)]
        o["blocks"][:] = look(self.states, o["blocks"])
        o["target_ids"][..., 0] = look(self.states, o["target_ids"][..., 0])
        o["target_ids"][..., 1] = look(self.ents, o["target_ids"][..., 1])
        o["stack_ids"][:] = look(self.items, o["stack_ids"])
        o["trade_ids"][:] = look(self.items, o["trade_ids"])
        o["effect_ids"][:] = look(self.effects, o["effect_ids"])
        o["vehicle_id"][:] = look(self.ents, o["vehicle_id"])
        o["ent_ids"][..., 0] = look(self.ents, o["ent_ids"][..., 0])
        o["ent_ids"][..., 1] = look(self.items, o["ent_ids"][..., 1])
        o["ent_ids"][..., 2] = look(self.items, o["ent_ids"][..., 2])
        o["ent_ids"][..., 3] = look(self.profs, o["ent_ids"][..., 3])
        o["menu"][..., 0] = look(self.menus, o["menu"][..., 0])
        return o


def to_mod(action):
    """Action indices -> the mod's action dict."""
    a = [int(x) for x in action]
    return {
        "forward": MOVE[a[0]], "strafe": MOVE[a[1]], "jump": bool(a[2]), "sneak": bool(a[3]),
        "sprint": bool(a[4]), "yaw": TURN[a[5]], "pitch": TURN[a[6]], "attack": a[7], "use": a[8],
        "hotbar": a[9], "slot": a[10], "click": a[11], "drop": a[12], "special": a[13], "button": a[14],
    }


def from_mod(act):
    """A recorded action (the mod's format, any turn in degrees) -> action indices."""
    turn = np.asarray(TURN)
    return np.array([
        MOVE.index(int(act["forward"])), MOVE.index(int(act["strafe"])),
        int(act["jump"]), int(act["sneak"]), int(act["sprint"]),
        int(np.abs(turn - act["yaw"]).argmin()), int(np.abs(turn - act["pitch"]).argmin()),
        int(act["attack"]), int(act["use"]), int(act["hotbar"]),
        int(act["slot"]), int(act["click"]), int(act["drop"]), int(act["special"]), int(act.get("button", 0)),
    ], dtype=np.int64)


def inventory_counts(raw):
    """{item id: total count} over the 36 main slots."""
    counts = {}
    for st in raw.get("inv", [])[:36]:
        counts[st[0]] = counts.get(st[0], 0) + st[1]
    return counts
