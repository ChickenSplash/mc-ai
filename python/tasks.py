"""Tasks: how an episode starts, what earns reward, and when it ends. The network itself only sees
the task's id (spec.TASKS), so one network learns them all.

Every task's reward has four sources, each logged on its own in TensorBoard (reward/*), so a
source that climbs while the useful numbers don't (a reward being gamed) stands out:

    survival      every task: health lost, dying.
    progress      the order itself (for mine: ore and stone mined, ore picked up).
    side_effects  every task: blocks broken or placed that the order didn't call for, with a large
                  cost for anything that looks player-made, so a bot sent for wood leaves your
                  world alone.
    guidance      optional hints towards good habits, given as the change in a score for where the
                  bot is (potential-based shaping): going back and forth earns exactly nothing.

Nothing here can be farmed: breaking a block the bot placed itself earns and costs nothing (the
mod reports those as `own`), and items picked up count only above the most held so far.

Rewards work on the mod's raw snapshots (prev -> obs) and the feature table (`self.table`, set by
the environment), so they can be changed at any time without touching what the network sees.
docs/rewards.html shows them all (`uv run make_docs.py` after changing anything here).
"""

import re
from collections import Counter
from functools import lru_cache

from spec import inventory_counts

# Block kinds, from the game's own tags (feature table), so modded blocks sort themselves.
# Built is checked before terrain: cut sandstone and stone bricks share tags with natural stone.
BUILT_TAGS = {
    "planks", "wool", "wool_carpets", "doors", "trapdoors", "fences", "fence_gates", "walls", "slabs",
    "stairs", "beds", "banners", "all_signs", "crops", "candles", "shulker_boxes", "buttons",
    "pressure_plates", "rails", "impermeable", "c:glass_blocks", "stone_bricks", "beehives", "anvil",
    "c:chests", "c:storage_blocks", "flower_pots", "c:cobblestones",
}
TERRAIN_TAGS = {
    "base_stone_overworld", "base_stone_nether", "substrate_overworld", "dirt", "sand", "c:gravels",
    "terracotta", "azalea_root_replaceable", "sculk_replaceable_world_gen", "c:end_stones", "ice", "snow",
    "c:sandstone/blocks",
}
PLANT_TAGS = {"logs", "leaves", "flowers", "saplings", "replaceable_by_trees", "replaceable"}
# Name words of crafted blocks that no tag covers (polished_granite, cut_copper, stone_bricks...).
BUILT_WORDS = {"polished", "bricks", "brick", "tiles", "chiseled", "cut", "smooth", "stripped", "mosaic",
               "concrete", "glazed", "lantern", "carpet", "glass", "pane", "bars", "lamp", "bulb", "grate",
               "copper", "cake", "cauldron", "prismarine", "purpur", "melon", "pumpkin"}
# Natural blocks the tags above miss, or whose names sound crafted.
NATURAL_BLOCKS = {"gravel", "tuff", "calcite", "clay", "obsidian", "amethyst_block", "moss_block",
                  "mud", "snow_block", "packed_ice", "blue_ice", "sculk", "dripstone_block", "magma_block"}
# Name words of plants no tag covers (often farmed: sugar cane, nether wart, bamboo...).
PLANT_WORDS = {"mushroom", "fungus", "wart", "shroomlight", "dripleaf", "vines", "kelp", "seagrass", "pickle",
               "bamboo", "cactus", "cane", "cocoa", "berry", "chorus", "lily", "moss", "roots", "stem"}
# Name words of natural odds and ends ('other'). A block nothing here recognises counts as built:
# when unsure, protect it.
NATURAL_WORDS = {"air", "water", "lava", "bubble", "coral", "amethyst", "bud", "cluster", "dripstone", "cobweb",
                 "sculk", "sulfur", "spike", "infested", "bedrock", "frogspawn", "egg", "glowstone", "gilded",
                 "crying", "portal"}
KINDS = ("ore", "built", "terrain", "plant", "other")

# Ore value by name word, for blocks (diamond_ore, deepslate_iron_ore) and their drops.
ORE_VALUE = {"coal": 1, "copper": 1, "quartz": 1, "iron": 2, "redstone": 2, "lapis": 3, "gold": 3,
             "emerald": 5, "diamond": 10, "debris": 10}
ORE_DROPS = {"coal", "raw_iron", "raw_copper", "raw_gold", "redstone", "lapis_lazuli", "diamond",
             "emerald", "quartz"}


def ore_value(name):
    words = re.split(r"[_:]", name)
    return max((ORE_VALUE.get(w, 0) for w in words), default=0) or 1


@lru_cache(maxsize=None)
def block_kind(table, state_id):
    """One of KINDS for a block state."""
    tags, name = table.state_tags(state_id), table.state_name(state_id)
    if table.state_air[state_id] or table.state_fluid[state_id]:
        return "other"
    if "c:ores" in tags or name.endswith("_ore"):
        return "ore"
    if name in NATURAL_BLOCKS:
        return "terrain"
    if (set(name.split("_")) & BUILT_WORDS or tags & BUILT_TAGS or table.state_block_entity[state_id]
            or "torch" in name):
        return "built"
    if tags & TERRAIN_TAGS:
        return "terrain"
    words = set(name.split("_"))
    if tags & PLANT_TAGS or words & PLANT_WORDS:
        return "plant"
    if words & NATURAL_WORDS:
        return "other"
    return "built"


class Task:
    """The base every task shares: survival and side effects. Subclasses add progress and
    guidance, and say which kinds of block their order allows breaking or placing."""

    name = "idle"
    max_steps = 1000
    table = None  # spec.Table, set by the environment

    # Amounts, here so docs/rewards.html shows exactly what the code uses.
    SURVIVAL = {"health point lost": -0.5, "death": -20.0}
    SIDE_EFFECTS = {"break built": -1.0, "break terrain": -0.02, "break plant": -0.02, "break other": -0.02,
                    "break ore": -0.02, "place": -0.02}
    PROGRESS = {}
    GUIDANCE = {}
    may_break = frozenset()  # block kinds the order needs broken: no side-effect cost
    may_place = frozenset()

    def __init__(self):
        self.origin = None  # where the episode started: {"pos": [x, y, z]}

    def start(self, obs):
        """A new episode (or a new order mid-episode) begins with this snapshot."""
        self.origin = {"pos": list(obs["pos"])} if obs.get("alive") else None

    def reset_msg(self):
        """Extra fields for the mod's reset message: commands, scenario, kit."""
        return {}

    def done(self, obs):
        return not obs.get("alive")

    def goal(self, obs):
        return None

    def rewards(self, prev, obs):
        """This step's reward by source (survival, progress, side_effects, guidance)."""
        if self.origin is None and prev.get("alive"):
            self.start(prev)
        parts = dict.fromkeys(("survival", "progress", "side_effects", "guidance"), 0.0)
        if not obs.get("alive"):
            parts["survival"] = self.SURVIVAL["death"]
            return parts  # guidance stays put: dying neither keeps nor hands back its score
        if not prev.get("alive"):
            return parts
        lost = max(0.0, prev["s"]["health"] - obs["s"]["health"])
        parts["survival"] = self.SURVIVAL["health point lost"] * lost
        broken = self.fresh_breaks(obs)
        for sid in broken:
            kind = block_kind(self.table, sid)
            if kind not in self.may_break:
                parts["side_effects"] += self.SIDE_EFFECTS["break " + kind]
        for sid, *_ in obs["ev"].get("placed", []):
            if block_kind(self.table, sid) not in self.may_place:
                parts["side_effects"] += self.SIDE_EFFECTS["place"]
        parts["progress"] = self.progress(prev, obs, broken)
        parts["guidance"] = self.potential(obs) - self.potential(prev)
        return parts

    @staticmethod
    def fresh_breaks(obs):
        """Blocks broken this step, less the ones the bot had placed itself (no reward, no cost)."""
        own = Counter(obs["ev"].get("own", []))
        fresh = []
        for sid in obs["ev"]["broken"]:
            if own[sid]:
                own[sid] -= 1
            else:
                fresh.append(sid)
        return fresh

    def progress(self, prev, obs, broken):
        return 0.0

    def potential(self, obs):
        """Guidance score for where the bot is; its change each step is the guidance reward."""
        return 0.0

    def metrics(self, prev, obs, parts, m):
        """Update the per-episode numbers `m` shown in TensorBoard: each reward source under
        reward/, then the task's own counts."""
        for k, v in parts.items():
            m["reward/" + k] = m.get("reward/" + k, 0.0) + v
        m["died"] = int(not obs.get("alive"))
        if not obs.get("alive"):
            return
        ev = obs["ev"]
        if ev.get("hurt"):
            m["hurt"] = m.get("hurt", 0) + ev["hurt"]
        for sid in self.fresh_breaks(obs):
            if block_kind(self.table, sid) == "built":
                m["built_broken"] = m.get("built_broken", 0) + 1
        m["placed"] = m.get("placed", 0) + len(ev.get("placed", []))


class StripMine(Task):
    """Strip mining while staying alive. Only stage 1 is built so far:
    1. Tunnel and mine ore underground, no mobs, no lava near the start.
    Planned: torches, lava and gravel, mobs (README "Ideas not built yet").
    """

    name = "mine"
    max_steps = 1500  # 5 minutes of game time at 4 ticks a step
    PROGRESS = {"ore mined (x ore value)": 1.0, "stone or dirt mined": 0.05, "ore item picked up": 0.1}
    GUIDANCE = {"per block tunnelled away from the start": 0.1, "per block below the starting height": -0.2}
    may_break = frozenset({"ore", "terrain", "other"})

    def __init__(self, stage=1):
        super().__init__()
        self.stage = stage
        self.most_held = {}

    def start(self, obs):
        super().start(obs)
        self.most_held = {}
        if obs.get("alive"):
            self.most_held = {k: v for k, v in inventory_counts(obs).items()
                              if self.table.item_names[k] in ORE_DROPS}

    def reset_msg(self):
        return {
            "commands": ["gamerule spawn_monsters false"],
            "scenario": {"type": "underground", "y": [-58, -40], "safe": 2},
            "kit": "mine",
            # Mobs and old drops around the new spot only: other bots share the world.
            "after": ["execute at {bot} run kill @e[type=!minecraft:player,distance=..48]"],
        }

    def progress(self, prev, obs, broken):
        r = 0.0
        for sid in broken:
            kind = block_kind(self.table, sid)
            if kind == "ore":
                r += self.PROGRESS["ore mined (x ore value)"] * ore_value(self.table.state_name(sid))
            elif kind == "terrain":
                r += self.PROGRESS["stone or dirt mined"]
        # Picking the drops up: only above the most held so far, so dropping and picking up earns nothing.
        for item, n in inventory_counts(obs).items():
            if self.table.item_names[item] in ORE_DROPS:
                best = self.most_held.get(item, 0)
                if n > best:
                    r += self.PROGRESS["ore item picked up"] * (n - best)
                    self.most_held[item] = n
        return r

    def away_and_down(self, obs):
        x0, y0, z0 = self.origin["pos"]
        x, y, z = obs["pos"]
        return ((x - x0) ** 2 + (z - z0) ** 2) ** 0.5, max(0.0, y0 - y)

    def potential(self, obs):
        if self.origin is None or not obs.get("alive"):
            return 0.0
        away, down = self.away_and_down(obs)
        return (self.GUIDANCE["per block tunnelled away from the start"] * away
                + self.GUIDANCE["per block below the starting height"] * down)

    def metrics(self, prev, obs, parts, m):
        super().metrics(prev, obs, parts, m)
        if not obs.get("alive"):
            return
        for sid in self.fresh_breaks(obs):
            kind = block_kind(self.table, sid)
            if kind == "ore":
                m["ores"] = m.get("ores", 0) + 1
                name = "ore_" + self.table.state_name(sid).replace("deepslate_", "").removesuffix("_ore")
                m[name] = m.get(name, 0) + 1
            elif kind == "terrain":
                m["blocks"] = m.get("blocks", 0) + 1
        if self.origin:
            away, down = self.away_and_down(obs)
            m["distance"], m["depth"] = round(away, 1), round(down, 1)


# Enchanted books worth making, by (enchantment, level); any other enchantment on a book is worth
# ENCHANT_OTHER. A book is worth the sum of its enchantments.
ENCHANT_VALUE = {("mending", 1): 10.0, ("efficiency", 5): 8.0, ("fortune", 3): 8.0, ("silk_touch", 1): 6.0,
                 ("protection", 4): 6.0}
ENCHANT_OTHER = 0.1


def book_value(table, stack):
    """What an item stack [id, count, durability, {enchantments}] is worth to the enchant order:
    only enchanted books count."""
    if not stack or not stack[0] or table.item_names[stack[0]] != "enchanted_book" or len(stack) < 4:
        return 0.0
    return sum(ENCHANT_VALUE.get((name, level), ENCHANT_OTHER) for name, level in stack[3].items())


class EnchantBooks(Task):
    """Making valuable enchanted books: experience at a farm (the enderman farm), then the
    enchanting table and the anvil.

    Scored only when the table or the anvil hands a book over (the mod's `enchanted` events), never
    for holding one, so picking books up or moving them around earns nothing. An anvil's result
    earns what it is worth above the two books that went into it: combining two Efficiency IV
    books into Efficiency V earns the difference, and merging two good books into one earns nothing.
    Experience is guidance: the score is the levels held, so spending them at the table costs a
    little, which a good book more than pays back.

    No training scenario yet (it needs a world with an enderman farm): for recordings and later.
    """

    name = "enchant"
    max_steps = 6000  # 20 minutes of game time
    PROGRESS = {"enchanted book made (x book value)": 1.0}
    GUIDANCE = {"per experience level held (up to 30)": 0.1}

    def progress(self, prev, obs, broken):
        r = 0.0
        for result, left, right in obs["ev"].get("enchanted", []):
            gain = book_value(self.table, result) - book_value(self.table, left) - book_value(self.table, right)
            r += self.PROGRESS["enchanted book made (x book value)"] * max(0.0, gain)
        return r

    def potential(self, obs):
        if not obs.get("alive"):
            return 0.0
        s = obs["s"]
        return self.GUIDANCE["per experience level held (up to 30)"] * min(30.0, s["xp_level"] + s.get("xp_progress", 0))

    def metrics(self, prev, obs, parts, m):
        super().metrics(prev, obs, parts, m)
        if obs.get("alive"):
            for result, *_ in obs["ev"].get("enchanted", []):
                if book_value(self.table, result) >= 1:
                    m["good_books"] = m.get("good_books", 0) + 1
            m["xp_level"] = obs["s"]["xp_level"]


class Idle(Task):
    """Stand still: what the bot does when told to stop."""


class Play(Task):
    """Recorded general play (anything a person does on a server). Not trained with RL; its
    reward (survival and side effects) is there for weighting recordings later."""

    name = "play"


TASK_CLASSES = {"mine": StripMine, "enchant": EnchantBooks, "idle": Idle, "play": Play}
