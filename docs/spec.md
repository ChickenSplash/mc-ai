# What the bot sees and does (spec v3)

Status: **spec v3 built** (mod 0.6.0, 2026-12-09), on top of spec v2 (mod 0.4.0, the same day), which replaced spec v1. The exact formats are in `python/spec.py` (docstring) and the mod's Javadoc. What v3 added is listed at the end; spec v2 recordings still load (`bc.py` repairs what they lack).

## The idea in one paragraph

v1 gives every block and item a hand-picked category number (64 block categories, 128 item categories), so most of the game collapses into "other", the numbers mean nothing by themselves, and every update needs the list edited. v2 describes things **by what they are like**, using data the game itself holds: a block's hardness, shape, tags, light and danger; an item's tool rules, damage, food and armour; a mob's health, size and attack. The mod builds these descriptions from the game's registries when it starts, so a block added in a future update arrives already described, and the network's input shape never changes.

## How the data travels

1. **Dictionary, once.** When a server starts, the mod writes a **feature table** to `recordings/tables/<hash>.json.gz`: one row of numbers for every block state, item, entity type, status effect and menu type in this game version. Block states, not just blocks, so a lit furnace, an open door or a waterlogged slab each have their own row (about 30,000 rows in 26.3, a few MB, sent once).
2. **Snapshots, every 4 ticks.** As in v1, a JSON snapshot, but cells and slots carry this run's numeric ids. Python looks each id up in the table, so snapshots stay small.
3. **Recordings** name their table by hash in their first line, so each stays readable however the game changes later.

The ids themselves never reach the network, only the rows they point to. So ids may differ between game versions without harm.

## Shared building blocks

- **Name words.** Every registry name is split into words (`deepslate_diamond_ore` → `deepslate`, `diamond`, `ore`) and each word is hashed into one of 4,096 learned embeddings, averaged. A new block with familiar words (`tuff_diamond_ore`) starts out close to what it resembles. No language model needed.
- **Tags.** A fixed list of vanilla and common (`c:`) tags, as on/off flags, with spare places for tags added later. Because Mojang tags new blocks (a new ore joins `c:ores`, a new wood joins `logs`), the model recognises them straight away.
- **Reserved room** in every table and list, as in v1, so things can be added without retraining from scratch.

## Blocks (one row per block state, about 64 numbers)

| Group | Contents |
|---|---|
| Shape and movement | air, full solid cube, has collision, collision height (slabs, paths), climbable, replaceable (grass), opaque, friction, speed factor (soul sand), jump factor, falls (sand, gravel) |
| Fluids | water, lava, other fluid, fluid level, waterlogged |
| Mining | hardness (scaled, plus "unbreakable"), blast resistance, needs the right tool to drop, which tool (pickaxe, axe, shovel, hoe), tier needed (stone, iron, diamond) |
| Danger | hurts on contact (magma, cactus, berry bush, campfire, powder snow), fire, flammable |
| Light and power | light given off, redstone power source |
| Use | opens a menu (chest, crafting table, furnace), holds items, bed, door or trapdoor, interactable |
| Looks | map colour (red, green, blue). Textures exist only on clients, so the map colour is the server's best "what it looks like" |
| Name and tags | name words, about 48 tag flags (ores by kind, `c:ores`, logs, leaves, planks, stone types, dirt, sand, crops, saplings, flowers, rails, beds, doors, fences, ice, portals...) |

Per cell, the snapshot adds **visible or not** (the same flood fill as v1), **block light** and **sky light**.

The grid stays **11 high × 15 × 15**, turned to face where the bot faces.

## Items (one row per item, plus a few numbers per stack)

| Group | Contents |
|---|---|
| Tool | mining speed against pickaxe, axe, shovel and hoe blocks, tier it can harvest, is a tool |
| Weapon | attack damage, attack speed, knockback, blocks attacks (shield) |
| Durability | maximum durability, max stack size |
| Food | hunger, saturation, eating time, has effects |
| Wearable | slot (head, chest, legs, feet, off hand), armour, toughness, knockback resistance |
| Places a block | yes or no, and **that block's row** (a torch item carries "gives light 14"; cobblestone carries its hardness) |
| Other | rarity; projectiles and ammunition through tags |
| Name and tags | name words, about 32 tag flags (swords, pickaxes, axes, logs, planks, coals, arrows, ores' raw items, food, armour...) |

Per stack: count as a share of the stack size, durability left, and enchantments (a fixed list of about 16 useful ones by level: efficiency, fortune, silk touch, sharpness, protection, unbreaking, mending...; others counted together).

**Slots:** all 41 of the player's own (main 36, armour 4, off hand), plus an **open menu** section (below).

**Tool pairings:** for the block under the crosshair only, the mod calculates the break time with each of the 9 hotbar items and whether it would drop. This answers "which tool for this?" directly. Doing it for every visible cell would cost too much server time; the tool rows and block rows let the network learn the rest.

## Mobs and other entities (one row per entity type, plus live numbers)

- **Type row:** name words, category (monster, creature, water, ambient, misc), width and height, max health, attack damage, movement speed, armour, follow range, fire immune, projectile, item, vehicle, tags (undead, arthropod, skeletons, raiders, illagers...).
- **Live, per entity** (16 nearest within 24 m, as v1): position and velocity relative to the bot, distance, health and health share, line of sight, targeting me, creeper fuse or drawing a bow or blocking, on fire, baby, **held item** (an item row) and, for dropped items, the item and count. Other players appear as players.

## The bot itself

As v1 (health, food, saturation, air, armour, fall distance, hurt, attack cooldown, using or blocking, sneaking, sprinting, selected slot, time of day, mining progress, alive), plus:

- **Last damage** as damage-type tag flags (fire, projectile, explosion, fall, drowning, freezing, lightning, bypasses armour...) instead of 8 fixed kinds.
- **Status effects:** up to 8 active, each an effect row (helpful, harmful or neutral, name words, colour) plus strength and time left.
- **Where:** dimension, height, and the biome's temperature, rainfall and name words; raining or thundering.
- **Experience level** and game mode.

## Open menu (new)

When a chest, crafting table, furnace or similar is open: the **menu type** (name words), up to **54 menu slots** (a double chest) each as an item stack, and 2 progress values (furnace cooking and fuel left) with spare room. Nothing open: the 2x2 crafting grid of your own inventory.

Always: the **item on the cursor** (picked up by a click and not yet put down), as an item stack. Without it the bot couldn't tell what it is carrying between two clicks.

The player's own inventory is always clickable, as it is to the server, so there is no "inventory open" state to track.

## Actions

| Choice | Options |
|---|---|
| forward, strafe | back / none / forward, left / none / right |
| jump, sneak, sprint | off / on |
| turn left-right, up-down | 11 steps from −60° to +60° (as v1) |
| attack, use | none / click / hold |
| hotbar | keep, or slot 1 to 9 |
| **slot click** (new) | none, one of 95 slots (54 menu + 41 own), or outside the window (drops what the cursor holds) |
| **click type** (new) | left (pick up or put down a stack), right (half a stack, or put down one), shift-click (send to the other side), swap with hotbar slot 1 to 9 (a number key over a slot), swap with off hand, throw one, throw the stack |
| **drop** (new) | none / one / whole stack |
| special | none, close menu, swap hands; rest reserved |

The v1 "deposit into the chest" special action goes: putting things in a chest is now done with real clicks, as a person does.

Moving a stack to a chosen slot takes two steps (left-click it, left-click the destination); shift-click moves it in one step to the first free space on the other side. These match what the game sends the server, so a recorded person's actions and the bot's are the same thing. One limit: one click per step. When a person clicks faster (dragging, rapid shift-clicks), each extra click is recorded as its own short step, with a snapshot taken just before it, so what is seen always comes before what is done.

## Orders

- **Task id** as v1 (`idle`, `mine`, `goto`, `chop`, plus `play` for recorded general play).
- **New: instruction words.** Up to 16 words of the chat order ("mine diamonds", "bring logs to the chest"), hashed like names. Unused for now; reserved so free-text orders can come later without retraining.
- **Goal position** as v1 (ahead, right, up, valid).

## Recording on the survival server

The same mod, with the bot side switched off (no bridge port, no lockstep, no bots, no Carpet needed). It records **every real player, all the time**, one file per player per session, split every hour, into `recordings/<server>/<player>/`. No opt-in or indicator (a private server; players are told). Size: about 4.5 MB per player-hour.

How a person's actions are read: movement keys, look direction, mining, attacking, using and the hotbar from what the server sees each tick; menu clicks, drops, hand swaps and closing a menu from the packets themselves. Two approximations: dragging items across slots is recorded as right clicks (one item each), and a double click (collect all) as a left click. With no other menu open, the menu section holds the 2x2 crafting grid and its result, so crafting in the inventory works the same way as at a table.

## What else changes

- `Vocab.java` goes; the feature table replaces it.
- Rewards in `tasks.py` use tags instead of category numbers: every block sorts into ore, terrain, plant, built or other (`docs/rewards.html` lists them).
- Each snapshot reports events since the last one, for rewards and filters (not shown to the network): blocks broken, which of those the player had placed there themselves (`own`), blocks placed with their position (`placed`, added in mod 0.5.0; older recordings lack it), and hits taken.
- The network: each table row (facts plus name words) goes through a small shared layer, giving a 16-number vector per block and 32 per item and entity type; the grid's vectors go through the 3D convolutions. About the same size as v1 (6.7M numbers).
- v1 demos and models are retired (they can't be converted: they only stored categories).

## Spec v3 (mod 0.6.0)

Found in the first survival recordings, all in one version:

- **Crash fixed:** mount inventories (horse, donkey, llama, camel, nautilus) have no registered menu type, and asking for it threw, which stopped the survival server twice on 2026-12-09. They are now menu row 2 ("mount inventory"). Every recorder hook now catches its own failures: a snapshot that fails ends that player's file (`{"end":"error"}`), pauses their recording for a minute, and after 20 failures recording switches off; the server never stops for it, and the shutdown always gets to save the world.
- **Enchanted books** carry their stored enchantments (they recorded as blank books before).
- **Right-clicking a mob or vehicle** (mounting, boats, carts, shearing, milking, opening a trade) records as a use click.
- **Riding:** `riding`, the vehicle's velocity and `xp_progress` in the self state, the vehicle's type as `vehicle_id`.
- **Villagers:** profession (name words, from a new `professions` list in the feature table) and level per villager in the entity list; a trade menu's offers (both costs as priced now, result with its enchantments, sold out, uses) in `trade_ids` and `trades`.
- **Enchanting table:** its three options (level cost, hinted enchantment and level) in `enchants` and the menu data. **Anvil:** its level cost in the menu data. Each result the table or anvil hands over is an `enchanted` event ([result, left input, right input]), for the enchant order's reward.
- **A new action part, `button`:** the open menu's choice N: picking a villager's trade (which fills the payment slots), an enchanting table's option, a stonecutter's recipe, a loom's pattern. These are their own packets, not slot clicks, so v2 never saw them.
- **A new order, `enchant`** (`tasks.EnchantBooks`): rewards in `docs/rewards.html`.

## Not built (possible later)

- A wider, coarser map beyond the 15 × 15 grid (for travel).
- Picking whole crafting recipes in one action (the recipe book). Crafting works through slot clicks for now.
- Sounds (a creeper hissing behind you).
