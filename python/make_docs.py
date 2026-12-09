"""Writes docs/rewards.html: every reward and cost per task, and what the bot sees and does,
straight from the code (tasks.py, spec.py), so the page can't drift from what training uses.

    uv run make_docs.py            # after changing tasks.py or spec.py
"""

import html
import math
import re
from datetime import date
from pathlib import Path

import spec
import tasks

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "rewards.html"

SOURCES = {
    "survival": ("Survival", "Every task, always on. An order is never worth dying for."),
    "progress": ("Progress", "The order itself: what the bot was asked to do."),
    "side_effects": ("Side effects", "Every task. Blocks broken or placed that the order didn't need. "
                                     "Player-made blocks cost the most, so the bot leaves builds alone."),
    "guidance": ("Guidance", "Hints towards good habits, paid as the change in a score for where the bot "
                             "is: walking back and forth earns exactly nothing."),
}
# When each reward line applies, by its key in tasks.py.
WHEN = {
    "health point lost": "for each point of health lost (a heart is 2 points)",
    "death": "once, when the bot dies; the episode ends there",
    "break built": "breaking anything that looks player-made: planks, glass, doors, chests, crops, torches...",
    "break terrain": "breaking stone, dirt, sand, gravel...",
    "break plant": "breaking logs, leaves, flowers, grass, crops that aren't in the crops tag...",
    "break other": "breaking natural odds and ends: cobwebs, dripstone, coral, amethyst...",
    "break ore": "breaking ore",
    "place": "placing a block, pouring a fluid or lighting a fire",
    "ore mined (x ore value)": "breaking ore, times its value (table below)",
    "stone or dirt mined": "breaking natural terrain",
    "ore item picked up": "each ore item above the most held so far this episode",
    "per block tunnelled away from the start": "the score rises 0.1 per block of horizontal distance from where the episode started",
    "per block below the starting height": "the score falls 0.2 per block below the starting height",
    "enchanted book made (x book value)": "each book the enchanting table or anvil hands over, times what it is "
        "worth (" + ", ".join(f"{n.replace('_', ' ')} {l}: {v:g}" for (n, l), v in tasks.ENCHANT_VALUE.items())
        + f"; any other enchantment {tasks.ENCHANT_OTHER:g}), less what the anvil's two inputs were worth",
    "per experience level held (up to 30)": "the score rises 0.1 per experience level held, up to 30",
}
KIND_INFO = {
    "ore": "ores (the c:ores tag, or a name ending _ore)",
    "built": "tags such as planks, glass, doors, stairs, slabs, crops; anything with a block entity "
             "(chests, furnaces, signs); torches; names with crafted words (polished, bricks, cut, smooth...); "
             "and anything not recognised as natural: when unsure, protect it",
    "terrain": "natural ground: stone, deepslate, dirt, sand, gravel, terracotta, clay, ice, snow...",
    "plant": "logs, leaves, flowers, saplings, grass; mushrooms, vines, sugar cane, nether wart, bamboo...",
    "other": "natural odds and ends: coral, dripstone, cobwebs, amethyst, sculk, bedrock...",
}
GROUPS = [
    ("The world around it", "#3f7fbf", ["blocks", "light"]),
    ("Its body", "#c0504d", ["self", "dmg", "where", "effect_ids", "effects"]),
    ("Inventory and menus", "#9b7b2f", ["stack_ids", "stacks", "menu", "enchants", "trade_ids", "trades"]),
    ("What is near and in sight", "#6a8f3a", ["vehicle_id", "ent_ids", "ent", "target_ids", "target", "tools"]),
    ("Its orders and last move", "#7b5ea7", ["task", "instruction", "goal", "prev_action"]),
]
ACTIONS = {
    "forward": "back, none, forward",
    "strafe": "right, none, left",
    "jump": "no, yes",
    "sneak": "no, yes",
    "sprint": "no, yes",
    "yaw": "turn left/right this step: " + ", ".join(f"{t:+d}°" for t in spec.TURN),
    "pitch": "look up/down this step: the same steps",
    "attack": "none, click once, hold (mining)",
    "use": "none, click once, hold (eating, blocking, bows)",
    "hotbar": "keep, or select slot 1 to 9",
    "slot": "menu click target: none, 54 menu slots, 41 own slots, outside the window",
    "click": "left, right, shift, swap with hotbar 1 to 9, swap with off hand, throw one, throw stack",
    "drop": "none, drop one, drop the stack",
    "special": "none, close the menu, swap hands (rest reserved)",
    "button": f"none, or the open menu's choice 1 to {spec.BUTTONS}: a villager's trade, an enchanting table's "
              "option, a stonecutter's recipe, a loom's pattern",
}


def esc(x):
    return html.escape(str(x))


def amount(v):
    return f"{v:+g}"


def bar(v, top=20.0):
    """A bar on a log scale, so -20 and +0.02 are both visible."""
    w = math.log10(1 + abs(v) * 100) / math.log10(1 + top * 100) * 100
    side = "pos" if v > 0 else "neg"
    return f'<span class="bar {side}" style="width:{w:.0f}%"></span>'


def obs_docs():
    """Key -> description, from spec.py's docstring."""
    out, key = {}, None
    for line in spec.__doc__.split("Observation", 1)[1].splitlines():
        m = re.match(r"^    (\w+)\s+(\([^)]*\))\s+(.*)$", line)
        if m:
            key = m.group(1)
            out[key] = m.group(3)
        elif key and line.startswith("     "):
            out[key] += " " + line.strip()
    return out


def kind_examples(table):
    """Blocks (not states: a wall has hundreds) per kind, judged by each block's first state."""
    counts = {k: 0 for k in tasks.KINDS}
    examples = {k: [] for k in tasks.KINDS}
    first = {}
    for sid, block in enumerate(table.state_block):
        first.setdefault(int(block), sid)
    for block, sid in first.items():
        k = tasks.block_kind(table, sid)
        counts[k] += 1
        if len(examples[k]) < 10:
            examples[k].append(table.block_names[block])
    return counts, examples


def task_section(cls):
    t = cls()
    rows = []
    groups = [("survival", t.SURVIVAL), ("progress", t.PROGRESS), ("side_effects", t.SIDE_EFFECTS),
              ("guidance", t.GUIDANCE)]
    for source, terms in groups:
        for key, v in terms.items():
            assert key in WHEN, f"describe '{key}' in make_docs.WHEN"
            note = ""
            if source == "side_effects" and key.startswith("break "):
                kind = key.removeprefix("break ")
                if kind in t.may_break:
                    note = '<span class="free">free: the order needs it</span>'
                    v = 0.0
            if source == "side_effects" and key == "place" and t.may_place:
                note = f'<span class="free">free for {", ".join(sorted(t.may_place))}</span>'
            rows.append(
                f'<tr class="src-{source}"><td><span class="dot"></span>{esc(SOURCES[source][0])}</td>'
                f'<td><b>{esc(key)}</b><div class="when">{esc(WHEN[key])}</div></td>'
                f'<td class="num">{amount(v) if v else "0"}</td><td class="barcell">{bar(v) if v else note}</td></tr>')
    doc = " ".join((cls.__doc__ or "").split()).split(". ")[0].rstrip(".") + "."
    return (f'<section class="task"><h3>{esc(t.name)} <small>{esc(doc)}</small></h3>'
            f'<p class="meta">Episode: up to {t.max_steps} steps ({t.max_steps * spec.FRAME_SKIP / 20 / 60:.1f} '
            f'minutes of game time) · ends early on death</p>'
            f'<table class="rewards"><thead><tr><th>Source</th><th>Event</th><th>Reward</th><th></th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></section>')


def main():
    tables = sorted(spec.TABLES.glob("*.json.gz"), key=lambda p: p.stat().st_mtime)
    table = spec.Table.load(tables[-1].name.removesuffix(".json.gz")) if tables else None

    # Rewards per task.
    task_html = "".join(task_section(cls) for cls in tasks.TASK_CLASSES.values())

    # Block kinds.
    kinds = ""
    if table:
        counts, examples = kind_examples(table)
        kind_rows = []
        for k in tasks.KINDS:
            allowed = [name for name, cls in tasks.TASK_CLASSES.items() if k in cls.may_break]
            cost = tasks.Task.SIDE_EFFECTS.get("break " + k, 0)
            kind_rows.append(
                f'<tr><td><b>{k}</b></td><td>{esc(KIND_INFO[k])}<div class="when">e.g. '
                f'{esc(", ".join(examples[k]))}</div></td><td class="num">{counts[k]:,}</td>'
                f'<td class="num">{amount(cost)}</td><td>{esc(", ".join(allowed) or "none")}</td></tr>')
        kinds = (f'<p>Every block state is sorted into one kind using the game\'s own tags (feature table '
                 f'<code>{esc(table.hash)}</code>, Minecraft {esc(table.game)}), so blocks added by an update or '
                 f'a mod sort themselves. Breaking a block the bot placed itself is always free.</p>'
                 f'<table class="kinds"><thead><tr><th>Kind</th><th>What counts</th><th>Blocks</th>'
                 f'<th>Cost to break</th><th>Free for orders</th></tr></thead><tbody>{"".join(kind_rows)}</tbody></table>')

    ores = "".join(f'<div class="ore"><span>{esc(k)}</span><b>{v}</b></div>'
                   for k, v in sorted(tasks.ORE_VALUE.items(), key=lambda kv: kv[1]))

    # Guidance worked example (mine).
    g = tasks.StripMine.GUIDANCE
    away, down = g["per block tunnelled away from the start"], g["per block below the starting height"]
    steps = [("Start", 0, 0), ("Tunnel 10 blocks", 10, 0), ("Dig 3 blocks down", 10, 3),
             ("Climb back up", 10, 0), ("Walk back to the start", 0, 0)]
    prev, rows = 0.0, []
    for label, a, d in steps:
        score = away * a + down * d
        rows.append(f'<tr><td>{label}</td><td class="num">{score:+.1f}</td><td class="num">{score - prev:+.1f}</td></tr>')
        prev = score
    guidance = ('<table class="small"><thead><tr><th>Mining: what the bot does</th><th>Score</th>'
                f'<th>Guidance paid</th></tr></thead><tbody>{"".join(rows)}</tbody></table>')

    # Observation.
    docs = obs_docs()
    space = spec.observation_space()
    total = sum(math.prod(s.shape) for s in space.spaces.values())
    assert {k for _, _, ks in GROUPS for k in ks} == set(space.spaces), "group every observation key in GROUPS"
    obs_html = []
    for title, colour, keys in GROUPS:
        n = sum(math.prod(space[k].shape) for k in keys)
        items = []
        for k in keys:
            size = math.prod(space[k].shape)
            shape = " × ".join(map(str, space[k].shape))
            w = math.log10(1 + size) / math.log10(1 + 2 * 11 * 15 * 15) * 100
            items.append(f'<div class="obs"><div class="obs-head"><code>{k}</code><span class="shape">{shape}'
                         f' = {size:,}</span></div><div class="obs-bar" style="width:{w:.0f}%;background:{colour}"></div>'
                         f'<div class="when">{esc(docs.get(k, ""))}</div></div>')
        obs_html.append(f'<div class="group" style="border-color:{colour}"><h4>{title} <small>{n:,} values</small>'
                        f'</h4>{"".join(items)}</div>')

    assert tuple(ACTIONS) == spec.ACTION_NAMES, "describe every action in make_docs.ACTIONS"
    act_rows = "".join(f'<tr><td><code>{k}</code></td><td class="num">{n}</td><td>{esc(ACTIONS[k])}</td></tr>'
                       for k, n in zip(spec.ACTION_NAMES, spec.ACTION_NVEC))

    source_cards = "".join(f'<div class="card src-{k}"><span class="dot"></span><h4>{esc(t)}</h4><p>{esc(d)}</p></div>'
                           for k, (t, d) in SOURCES.items())

    page = TEMPLATE.format(
        today=date.today().isoformat(), cards=source_cards, tasks=task_html, kinds=kinds, ores=ores,
        guidance=guidance, obs="".join(obs_html), total=f"{total:,}", actions=act_rows,
        frame=spec.FRAME_SKIP, per_sec=20 // spec.FRAME_SKIP, n_actions=len(spec.ACTION_NAMES),
    )
    OUT.write_text(page, encoding="utf-8")
    print(f"wrote {OUT}")


TEMPLATE = """<!DOCTYPE html>
<html lang="en-GB">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>mc-ai · rewards and what the bot sees</title>
<style>
:root {{
  --bg: #f7f6f3; --panel: #ffffff; --text: #1f2328; --muted: #656d76; --line: #e3e1db;
  --pos: #2e8b57; --neg: #c2413b; --free: #2e8b57;
  --survival: #c2413b; --progress: #2e8b57; --side_effects: #c98a1b; --guidance: #3f7fbf;
}}
@media (prefers-color-scheme: dark) {{
  :root {{ --bg: #16181c; --panel: #1f2228; --text: #e6e6e6; --muted: #9aa1a9; --line: #30343b;
          --pos: #4cb37a; --neg: #e0605a; --free: #4cb37a; }}
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: var(--bg); color: var(--text);
       font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }}
main {{ max-width: 1040px; margin: 0 auto; padding: 32px 20px 64px; }}
h1 {{ font-size: 28px; margin: 0 0 4px; }}
h2 {{ font-size: 21px; margin: 48px 0 12px; padding-top: 8px; border-top: 1px solid var(--line); }}
h3 {{ font-size: 18px; margin: 0 0 4px; }}
h3 small, h4 small {{ font-weight: 400; color: var(--muted); font-size: 14px; margin-left: 6px; }}
h4 {{ margin: 0 0 8px; font-size: 15px; }}
p {{ margin: 6px 0 12px; }}
code {{ font: 13px ui-monospace, "JetBrains Mono", monospace; background: var(--line); padding: 1px 5px; border-radius: 4px; }}
.lead {{ color: var(--muted); }}
nav a {{ color: var(--guidance); margin-right: 14px; text-decoration: none; }}
.formula {{ font: 15px ui-monospace, monospace; background: var(--panel); border: 1px solid var(--line);
           border-radius: 8px; padding: 12px 16px; margin: 16px 0; }}
.cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }}
.card {{ background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px;
        border-top: 4px solid var(--c); }}
.card p {{ margin: 0; color: var(--muted); font-size: 14px; }}
.card h4 {{ display: inline; }}
.src-survival {{ --c: var(--survival); }} .src-progress {{ --c: var(--progress); }}
.src-side_effects {{ --c: var(--side_effects); }} .src-guidance {{ --c: var(--guidance); }}
.dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; background: var(--c); margin-right: 8px; }}
section.task {{ background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 16px 18px; margin: 14px 0; }}
.meta {{ color: var(--muted); font-size: 13px; margin: 0 0 10px; }}
table {{ width: 100%; border-collapse: collapse; }}
th {{ text-align: left; font-size: 12px; text-transform: uppercase; letter-spacing: .04em; color: var(--muted);
     font-weight: 600; padding: 6px 8px; border-bottom: 1px solid var(--line); }}
td {{ padding: 8px; border-bottom: 1px solid var(--line); vertical-align: top; }}
tr:last-child td {{ border-bottom: 0; }}
td.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; font-weight: 600; }}
.rewards td:first-child {{ white-space: nowrap; width: 150px; }}
.rewards td.num {{ width: 80px; }}
.barcell {{ width: 34%; }}
.bar {{ display: block; height: 12px; border-radius: 3px; margin-top: 5px; min-width: 3px; }}
.bar.pos {{ background: var(--pos); }} .bar.neg {{ background: var(--neg); }}
.free {{ color: var(--free); font-size: 13px; }}
.when {{ color: var(--muted); font-size: 13px; }}
.kinds, .small {{ background: var(--panel); border: 1px solid var(--line); border-radius: 10px; }}
.small {{ max-width: 560px; }}
.ores {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0; }}
.ore {{ background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 6px 12px; }}
.ore span {{ color: var(--muted); margin-right: 8px; }}
.guards li {{ margin: 6px 0; }}
.groups {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 12px; }}
.group {{ background: var(--panel); border: 1px solid var(--line); border-left: 5px solid; border-radius: 10px; padding: 14px 16px; }}
.obs {{ margin: 10px 0 14px; }}
.obs-head {{ display: flex; justify-content: space-between; gap: 8px; }}
.shape {{ color: var(--muted); font: 12px ui-monospace, monospace; }}
.obs-bar {{ height: 6px; border-radius: 3px; margin: 4px 0; opacity: .8; }}
footer {{ margin-top: 48px; color: var(--muted); font-size: 13px; }}
</style>
</head>
<body>
<main>
<h1>mc-ai · rewards and what the bot sees</h1>
<p class="lead">Generated from the code (<code>python/tasks.py</code>, <code>python/spec.py</code>) on {today}.
Run <code>uv run make_docs.py</code> in <code>python/</code> after changing either.</p>
<nav><a href="#rewards">Rewards</a><a href="#kinds">Block kinds</a><a href="#guidance">Guidance</a>
<a href="#guards">Guards</a><a href="#sees">What it sees</a><a href="#does">What it does</a></nav>

<h2 id="rewards">How a step is scored</h2>
<p>The bot acts every {frame} ticks ({per_sec} times a second). After each step, its reward is the sum of
four sources. TensorBoard graphs each one separately (<code>reward/*</code>), so if one climbs while the
useful numbers (ores, blocks) don't, the bot has found a way to game it.</p>
<div class="formula">reward = survival + progress + side effects + guidance</div>
<div class="cards">{cards}</div>

<h2>Rewards per order</h2>
<p>Bars use a log scale so that a −20 death and a +0.02 block both show.</p>
{tasks}

<h2 id="kinds">Block kinds</h2>
{kinds}
<h3 style="margin-top:20px">Ore values</h3>
<p>The reward for mining an ore block, by the word in its name (deepslate ores count the same).</p>
<div class="ores">{ores}</div>

<h2 id="guidance">Guidance: a score for where it is</h2>
<p>Instead of paying per block moved (which a bot farms by walking back and forth), guidance keeps a score
for the bot's current position and pays the <b>change</b> in that score. Any route back to the same spot
adds up to exactly zero, so the only way to gain is to really get somewhere useful. Dying pays nothing
either way.</p>
{guidance}

<h2 id="guards">Guards against gaming the reward</h2>
<ul class="guards">
<li><b>No place-and-break loop:</b> the mod reports blocks the bot breaks where it had placed one itself
(<code>own</code>). They earn nothing and cost nothing, while placing costs a little, so a loop always loses.</li>
<li><b>No drop-and-pick-up loop:</b> ore items count only above the most held so far in the episode.</li>
<li><b>No back-and-forth:</b> guidance is a change in score, so it adds up to where the bot ends, not how far it walks.</li>
<li><b>Hands off builds:</b> breaking anything player-made costs 1, as much as a coal ore earns.</li>
<li><b>Timeouts are not deaths:</b> when 5 minutes run out, the learner estimates what was still to come
instead of treating it as nothing, so the bot doesn't learn to give up near the end.</li>
<li><b>Watch it:</b> <code>uv run play.py</code> shows the bot in game; most tricks are obvious within seconds.</li>
<li><b>Not built yet:</b> a pull towards human play during RL (a penalty for drifting far from the copied
model), once there are hours of recordings to copy.</li>
</ul>

<h2 id="sees">What the bot sees</h2>
<p>Each step it gets <b>{total} numbers</b>. Blocks, items and creatures come as ids that the network
looks up in the feature table (hardness, tool speeds, health, tags, name words...), so it knows what a
block is like without ever having seen it. Bars show how many values each part has (log scale).</p>
<div class="groups">{obs}</div>

<h2 id="does">What the bot does</h2>
<p>Every step it chooses one option in each of these {n_actions} parts at once, like a player pressing several
keys together.</p>
<table class="kinds"><thead><tr><th>Part</th><th>Options</th><th>Meaning</th></tr></thead><tbody>{actions}</tbody></table>

<footer>mc-ai · docs/rewards.html · generated, don't edit by hand</footer>
</main>
</body>
</html>
"""

if __name__ == "__main__":
    main()
