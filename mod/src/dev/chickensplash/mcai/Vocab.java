package dev.chickensplash.mcai;

import java.util.IdentityHashMap;
import java.util.Map;
import java.util.Set;
import net.minecraft.core.BlockPos;
import net.minecraft.core.component.DataComponents;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.world.damagesource.DamageSource;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.monster.Enemy;
import net.minecraft.world.item.BlockItem;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.BlockGetter;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.state.BlockState;

/**
 * Observation vocabulary v1: every block, item, entity and damage type is folded into a small,
 * fixed set of categories. The numbers are part of the trained network's input, so never
 * renumber one: add new categories in the reserved space at the end instead (Python's
 * {@code spec.py} only needs the vocabulary sizes, which already include that space).
 */
final class Vocab {
    static final int BLOCKS = 64, ITEMS = 128, ENTITIES = 64, DAMAGE = 8;

    // Blocks. 0 means "not visible from where the player is".
    static final int B_UNKNOWN = 0, B_AIR = 1, B_STONE = 2, B_DEEPSLATE = 3, B_TUFF = 4, B_GRANITE_ETC = 5,
            B_DIRT = 6, B_GRAVEL = 7, B_SAND = 8, B_BEDROCK = 9, B_COAL_ORE = 10, B_IRON_ORE = 11,
            B_COPPER_ORE = 12, B_GOLD_ORE = 13, B_REDSTONE_ORE = 14, B_LAPIS_ORE = 15, B_DIAMOND_ORE = 16,
            B_EMERALD_ORE = 17, B_WATER = 18, B_LAVA = 19, B_TORCH = 20, B_CHEST = 21, B_CRAFTING = 22,
            B_FURNACE = 23, B_LOG = 24, B_LEAVES = 25, B_PLANKS = 26, B_RAIL = 27, B_SPAWNER = 28,
            B_COBWEB = 29, B_CLIMBABLE = 30, B_OBSIDIAN = 31, B_MAGMA = 32, B_AMETHYST = 33, B_GEODE = 34,
            B_DRIPSTONE = 35, B_SNOW_ICE = 36, B_PLANT = 37, B_MOSS = 38, B_SCULK = 39, B_CLAY = 40,
            B_GLASS = 41, B_FIRE = 42, B_DOOR = 43, B_VALUABLE = 45, B_OTHER_SOLID = 47,
            B_OTHER_PASSABLE = 48, B_OTHER_LIQUID = 49, B_SURFACE = 50, B_COBBLE = 51;

    // Items. Tools are base + tier (wooden, stone, copper, iron, golden, diamond, netherite).
    static final int I_EMPTY = 0, I_OTHER = 1, I_PICKAXE = 2, I_SWORD = 9, I_AXE = 16, I_SHOVEL = 23,
            I_HOE = 30, I_SHIELD = 31, I_TORCH = 32, I_BOW = 33, I_CROSSBOW = 34, I_ARROW = 35, I_FOOD = 36,
            I_ROTTEN_FLESH = 37, I_COBBLE = 38, I_DIRT = 39, I_GRAVEL = 40, I_SAND = 41, I_OTHER_BLOCK = 42,
            I_STONE_BLOCK = 43, I_HELMET = 71, I_CHESTPLATE = 72, I_LEGGINGS = 73, I_BOOTS = 74;
    private static final String[] TIERS = {"wooden", "stone", "copper", "iron", "golden", "diamond", "netherite"};
    private static final Map<String, Integer> NAMED_ITEMS = Map.ofEntries(
            Map.entry("shield", I_SHIELD), Map.entry("bow", I_BOW), Map.entry("crossbow", I_CROSSBOW),
            Map.entry("rotten_flesh", I_ROTTEN_FLESH),
            Map.entry("cobblestone", I_COBBLE), Map.entry("cobbled_deepslate", I_COBBLE),
            Map.entry("dirt", I_DIRT), Map.entry("gravel", I_GRAVEL), Map.entry("sand", I_SAND), Map.entry("red_sand", I_SAND),
            Map.entry("stone", I_STONE_BLOCK), Map.entry("deepslate", I_STONE_BLOCK), Map.entry("tuff", I_STONE_BLOCK),
            Map.entry("granite", I_STONE_BLOCK), Map.entry("diorite", I_STONE_BLOCK), Map.entry("andesite", I_STONE_BLOCK),
            Map.entry("calcite", I_STONE_BLOCK),
            Map.entry("coal", 44), Map.entry("charcoal", 44), Map.entry("raw_iron", 45), Map.entry("raw_copper", 46),
            Map.entry("raw_gold", 47), Map.entry("redstone", 48), Map.entry("lapis_lazuli", 49), Map.entry("diamond", 50),
            Map.entry("emerald", 51), Map.entry("iron_ingot", 52), Map.entry("gold_ingot", 53), Map.entry("copper_ingot", 54),
            Map.entry("flint", 55), Map.entry("amethyst_shard", 56), Map.entry("bone", 57), Map.entry("string", 58),
            Map.entry("gunpowder", 59), Map.entry("spider_eye", 60), Map.entry("ender_pearl", 61),
            Map.entry("water_bucket", 62), Map.entry("bucket", 63), Map.entry("lava_bucket", 64),
            Map.entry("stick", 67), Map.entry("crafting_table", 68), Map.entry("furnace", 69), Map.entry("chest", 70),
            Map.entry("ladder", 75), Map.entry("rail", 76), Map.entry("raw_iron_block", 77), Map.entry("raw_copper_block", 77),
            Map.entry("raw_gold_block", 77), Map.entry("pointed_dripstone", 80));

    // Entities.
    static final int E_NONE = 0, E_OTHER = 1, E_ZOMBIE = 2, E_SKELETON = 3, E_CREEPER = 4, E_SPIDER = 5,
            E_CAVE_SPIDER = 6, E_ENDERMAN = 7, E_SLIME = 8, E_WITCH = 9, E_SILVERFISH = 10, E_OTHER_HOSTILE = 11,
            E_OTHER_LIVING = 12, E_ITEM = 13, E_XP = 14, E_PROJECTILE = 15, E_TNT_FALLING = 16, E_PLAYER = 17,
            E_BAT = 18, E_WARDEN = 19, E_VILLAGER_GOLEM = 20;

    // Damage: 0 none, 1 melee, 2 projectile, 3 explosion, 4 fire or lava, 5 fall, 6 drowning or suffocation, 7 other.

    private static final Map<Block, Integer> BLOCK_CACHE = new IdentityHashMap<>();
    private static final Map<Item, Integer> ITEM_CACHE = new IdentityHashMap<>();

    private Vocab() {
    }

    static int block(BlockState s, BlockGetter level, BlockPos pos) {
        Integer c = BLOCK_CACHE.get(s.getBlock());
        if (c == null) {
            String n = BuiltInRegistries.BLOCK.getKey(s.getBlock()).getPath();
            c = classifyBlock(n, s, s.getCollisionShape(level, pos).isEmpty());
            BLOCK_CACHE.put(s.getBlock(), c);
        }
        return c;
    }

    private static final Set<String> DIRT = Set.of("dirt", "grass_block", "coarse_dirt", "rooted_dirt", "podzol",
            "mycelium", "mud", "packed_mud", "dirt_path", "farmland", "muddy_mangrove_roots");
    private static final Set<String> VALUABLE = Set.of("raw_iron_block", "raw_copper_block", "raw_gold_block",
            "iron_block", "gold_block", "diamond_block", "emerald_block", "lapis_block", "redstone_block",
            "copper_block", "coal_block", "ancient_debris", "nether_quartz_ore");

    static int classifyBlock(String n, BlockState s, boolean passable) {
        if (n.startsWith("infested_")) n = n.substring("infested_".length());
        if (n.equals("air") || n.equals("cave_air") || n.equals("void_air")) return B_AIR;
        if (n.equals("lava")) return B_LAVA;
        if (n.equals("water") || n.equals("bubble_column")) return B_WATER;
        if (VALUABLE.contains(n)) return B_VALUABLE;
        if (n.endsWith("_ore")) {
            if (n.contains("coal")) return B_COAL_ORE;
            if (n.contains("iron")) return B_IRON_ORE;
            if (n.contains("copper")) return B_COPPER_ORE;
            if (n.contains("gold")) return B_GOLD_ORE;
            if (n.contains("redstone")) return B_REDSTONE_ORE;
            if (n.contains("lapis")) return B_LAPIS_ORE;
            if (n.contains("diamond")) return B_DIAMOND_ORE;
            if (n.contains("emerald")) return B_EMERALD_ORE;
            return B_VALUABLE;
        }
        if (n.equals("cobblestone") || n.equals("mossy_cobblestone") || n.equals("cobbled_deepslate")) return B_COBBLE;
        if (n.equals("stone") || n.equals("smooth_stone") || n.endsWith("stone_bricks")) return B_STONE;
        if (n.contains("deepslate")) return B_DEEPSLATE;
        if (n.contains("tuff")) return B_TUFF;
        if (n.contains("granite") || n.contains("diorite") || n.contains("andesite")) return B_GRANITE_ETC;
        if (n.equals("bedrock")) return B_BEDROCK;
        if (DIRT.contains(n)) return B_DIRT;
        if (n.endsWith("gravel")) return B_GRAVEL;
        if (n.equals("sand") || n.equals("red_sand") || n.equals("suspicious_sand")) return B_SAND;
        if (n.contains("torch")) return B_TORCH;
        if (n.endsWith("chest") || n.equals("barrel")) return B_CHEST;
        if (n.equals("crafting_table")) return B_CRAFTING;
        if (n.endsWith("furnace") || n.equals("smoker")) return B_FURNACE;
        if (n.endsWith("_log") || n.endsWith("_wood") || n.endsWith("_stem") || n.endsWith("_hyphae")) return B_LOG;
        if (n.endsWith("_leaves")) return B_LEAVES;
        if (n.contains("planks") || n.endsWith("_fence")) return B_PLANKS;
        if (n.endsWith("rail")) return B_RAIL;
        if (n.endsWith("spawner")) return B_SPAWNER;
        if (n.equals("cobweb")) return B_COBWEB;
        if (n.equals("ladder") || n.endsWith("vine") || n.endsWith("vines") || n.equals("scaffolding")) return B_CLIMBABLE;
        if (n.endsWith("obsidian")) return B_OBSIDIAN;
        if (n.equals("magma_block")) return B_MAGMA;
        if (n.contains("amethyst")) return B_AMETHYST;
        if (n.equals("calcite") || n.equals("smooth_basalt")) return B_GEODE;
        if (n.contains("dripstone")) return B_DRIPSTONE;
        if (n.contains("snow") || n.endsWith("ice")) return B_SNOW_ICE;
        if (n.startsWith("moss") || n.contains("azalea")) return B_MOSS;
        if (n.contains("sculk")) return B_SCULK;
        if (n.equals("clay")) return B_CLAY;
        if (n.contains("glass")) return B_GLASS;
        if (n.endsWith("fire")) return B_FIRE;
        if (n.endsWith("door")) return B_DOOR;
        if (n.contains("sandstone") || n.contains("terracotta") || n.contains("concrete")) return B_SURFACE;
        if (passable) {
            if (!s.getFluidState().isEmpty() && !s.getFluidState().isSource()) return B_OTHER_LIQUID;
            for (String p : new String[]{"flower", "grass", "fern", "mushroom", "lichen", "bush", "sapling", "kelp",
                    "seagrass", "roots", "sprouts", "dripleaf", "spore", "berr", "tulip", "orchid", "allium", "daisy",
                    "dandelion", "poppy", "bluet", "lily", "petals", "carpet"})
                if (n.contains(p)) return B_PLANT;
            return B_OTHER_PASSABLE;
        }
        return B_OTHER_SOLID;
    }

    static int item(ItemStack stack) {
        if (stack.isEmpty()) return I_EMPTY;
        Item it = stack.getItem();
        Integer c = ITEM_CACHE.get(it);
        if (c == null) {
            c = classifyItem(BuiltInRegistries.ITEM.getKey(it).getPath(), stack);
            ITEM_CACHE.put(it, c);
        }
        return c;
    }

    private static int classifyItem(String n, ItemStack stack) {
        Integer named = NAMED_ITEMS.get(n);
        if (named != null) return named;
        int[] bases = {I_PICKAXE, I_SWORD, I_AXE, I_SHOVEL};
        String[] kinds = {"_pickaxe", "_sword", "_axe", "_shovel"};
        for (int k = 0; k < kinds.length; k++)
            if (n.endsWith(kinds[k]))
                for (int t = 0; t < TIERS.length; t++)
                    if (n.equals(TIERS[t] + kinds[k])) return bases[k] + t;
        if (n.endsWith("_hoe")) return I_HOE;
        if (n.contains("torch")) return I_TORCH;
        if (n.endsWith("arrow")) return I_ARROW;
        if (n.endsWith("_helmet")) return I_HELMET;
        if (n.endsWith("_chestplate")) return I_CHESTPLATE;
        if (n.endsWith("_leggings")) return I_LEGGINGS;
        if (n.endsWith("_boots")) return I_BOOTS;
        if (stack.get(DataComponents.FOOD) != null) return I_FOOD;
        if (n.endsWith("_log") || n.endsWith("_wood") || n.endsWith("_stem")) return 65;
        if (n.endsWith("_planks")) return 66;
        if (n.endsWith("rail")) return 76;
        if (n.endsWith("_ore")) return 78;
        if (n.endsWith("_nugget")) return 79;
        if (stack.getItem() instanceof BlockItem) return I_OTHER_BLOCK;
        return I_OTHER;
    }

    static int entity(Entity e) {
        String n = BuiltInRegistries.ENTITY_TYPE.getKey(e.getType()).getPath();
        switch (n) {
            case "zombie", "husk", "drowned", "zombie_villager" -> {
                return E_ZOMBIE;
            }
            case "skeleton", "stray", "bogged", "wither_skeleton", "parched" -> {
                return E_SKELETON;
            }
            case "creeper" -> {
                return E_CREEPER;
            }
            case "spider" -> {
                return E_SPIDER;
            }
            case "cave_spider" -> {
                return E_CAVE_SPIDER;
            }
            case "enderman" -> {
                return E_ENDERMAN;
            }
            case "slime", "magma_cube" -> {
                return E_SLIME;
            }
            case "witch" -> {
                return E_WITCH;
            }
            case "silverfish", "endermite" -> {
                return E_SILVERFISH;
            }
            case "item" -> {
                return E_ITEM;
            }
            case "experience_orb" -> {
                return E_XP;
            }
            case "tnt", "falling_block" -> {
                return E_TNT_FALLING;
            }
            case "player" -> {
                return E_PLAYER;
            }
            case "bat" -> {
                return E_BAT;
            }
            case "warden" -> {
                return E_WARDEN;
            }
            case "villager", "iron_golem", "wandering_trader" -> {
                return E_VILLAGER_GOLEM;
            }
            default -> {
                if (n.contains("arrow") || n.contains("fireball") || n.endsWith("potion") || n.equals("trident")
                        || n.equals("snowball") || n.equals("egg") || n.equals("ender_pearl")) return E_PROJECTILE;
                if (e instanceof Enemy) return E_OTHER_HOSTILE;
                if (e instanceof LivingEntity) return E_OTHER_LIVING;
                return E_OTHER;
            }
        }
    }

    static int damage(DamageSource src) {
        if (src == null) return 0;
        String n = src.typeHolder().getRegisteredName();
        n = n.substring(n.indexOf(':') + 1);
        return switch (n) {
            case "mob_attack", "mob_attack_no_aggro", "player_attack", "sting", "sonic_boom" -> 1;
            case "arrow", "trident", "mob_projectile", "thrown", "fireball", "wither_skull", "spit", "unattributed_fireball" -> 2;
            case "explosion", "player_explosion", "fireworks", "bad_respawn_point" -> 3;
            case "lava", "in_fire", "on_fire", "hot_floor", "campfire" -> 4;
            case "fall", "stalagmite", "falling_stalactite", "falling_block", "falling_anvil" -> 5;
            case "drown", "in_wall", "cramming", "freeze" -> 6;
            default -> 7;
        };
    }
}
