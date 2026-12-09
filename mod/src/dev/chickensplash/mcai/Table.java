package dev.chickensplash.mcai;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.io.Writer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;
import java.util.zip.GZIPOutputStream;
import net.minecraft.SharedConstants;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.core.Holder;
import net.minecraft.core.component.DataComponents;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.resources.Identifier;
import net.minecraft.tags.FluidTags;
import net.minecraft.tags.TagKey;
import net.minecraft.world.effect.MobEffect;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.ai.attributes.Attribute;
import net.minecraft.world.entity.ai.attributes.AttributeSupplier;
import net.minecraft.world.entity.ai.attributes.Attributes;
import net.minecraft.world.entity.ai.attributes.DefaultAttributes;
import net.minecraft.world.food.FoodProperties;
import net.minecraft.world.inventory.MenuType;
import net.minecraft.world.item.BlockItem;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.component.Consumable;
import net.minecraft.world.item.component.ItemAttributeModifiers;
import net.minecraft.world.item.equipment.Equippable;
import net.minecraft.world.level.EmptyBlockGetter;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Fallable;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.block.state.properties.BlockStateProperties;
import net.minecraft.world.level.material.FluidState;
import net.minecraft.world.phys.shapes.VoxelShape;

/**
 * The feature table (spec v2): plain facts about every block state, item, entity type, status
 * effect, menu type and villager profession in this game version, taken from the game's own registries and tags. The
 * snapshots only carry numeric ids; Python looks the facts up here and turns them into features,
 * so nothing about blocks or items is hand-written and new content arrives already described.
 *
 * <p>Ids are the registries' own: block states by {@link Block#getId}, items, entity types,
 * effects and menus by their registry ids. Written once per game version to
 * {@code <data>/tables/<hash>.json.gz}; snapshots and recordings name it by hash.
 */
final class Table {
    /** Reference blocks each item's mining speed and harvesting are measured against. */
    static final List<String> TOOL_REFS = List.of("stone", "deepslate", "iron_ore", "diamond_ore", "obsidian",
            "oak_log", "oak_planks", "dirt", "gravel", "cobweb", "white_wool", "oak_leaves");

    final String hash;
    final Path path;

    private Table(String hash, Path path) {
        this.hash = hash;
        this.path = path;
    }

    /** Builds the table and writes it to {@code dir/tables/<hash>.json.gz} unless it is there already. */
    static Table build(Path dir) throws IOException {
        JsonObject t = new JsonObject();
        t.addProperty("game", SharedConstants.getCurrentVersion().name());
        t.add("tool_refs", strings(TOOL_REFS.stream()));
        t.add("blocks", blocks());
        t.add("states", states());
        t.add("items", items());
        t.add("entities", entities());
        t.add("effects", effects());
        JsonObject menus = new JsonObject();
        menus.add("names", strings(BuiltInRegistries.MENU.stream().map(m -> key(BuiltInRegistries.MENU.getKey(m)))));
        t.add("menus", menus);
        JsonObject professions = new JsonObject();
        professions.add("names", strings(BuiltInRegistries.VILLAGER_PROFESSION.stream()
                .map(v -> key(BuiltInRegistries.VILLAGER_PROFESSION.getKey(v)))));
        t.add("professions", professions);

        String json = t.toString();
        String hash;
        try {
            byte[] d = MessageDigest.getInstance("SHA-1").digest(json.getBytes(StandardCharsets.UTF_8));
            hash = HexFormat.of().formatHex(d).substring(0, 12);
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
        Path path = dir.resolve("tables").resolve(hash + ".json.gz");
        if (!Files.exists(path)) {
            Files.createDirectories(path.getParent());
            Path tmp = path.resolveSibling(hash + ".tmp");
            try (Writer w = new OutputStreamWriter(new GZIPOutputStream(Files.newOutputStream(tmp)), StandardCharsets.UTF_8)) {
                w.write(json);
            }
            Files.move(tmp, path);
        }
        return new Table(hash, path);
    }

    /** Per block: name, tags, and facts shared by all its states. */
    private static JsonObject blocks() {
        Cols c = new Cols();
        JsonArray names = new JsonArray(), tags = new JsonArray();
        for (Block b : BuiltInRegistries.BLOCK) {
            names.add(key(BuiltInRegistries.BLOCK.getKey(b)));
            tags.add(tags(BuiltInRegistries.BLOCK.wrapAsHolder(b).tags()));
            c.add("resistance", b.getExplosionResistance());
            c.add("friction", b.getFriction());
            c.add("speed_factor", b.getSpeedFactor());
            c.add("jump_factor", b.getJumpFactor());
            c.add("falls", b instanceof Fallable ? 1 : 0);
        }
        JsonObject o = c.json();
        o.add("names", names);
        o.add("tags", tags);
        return o;
    }

    /** Per block state, in id order: its block's index and what differs between states. */
    private static JsonObject states() {
        Cols c = new Cols();
        JsonArray block = new JsonArray();
        EmptyBlockGetter g = EmptyBlockGetter.INSTANCE;
        BlockPos o = BlockPos.ZERO;
        for (int id = 0; id < Block.BLOCK_STATE_REGISTRY.size(); id++) {
            BlockState s = Block.BLOCK_STATE_REGISTRY.byId(id);
            block.add(BuiltInRegistries.BLOCK.getId(s.getBlock()));
            VoxelShape shape = s.getCollisionShape(g, o);
            FluidState f = s.getFluidState();
            c.add("air", s.isAir() ? 1 : 0);
            c.add("full", s.isCollisionShapeFullBlock(g, o) ? 1 : 0);
            c.add("collision_height", shape.isEmpty() ? 0 : r3(shape.max(Direction.Axis.Y)));
            c.add("opaque", s.canOcclude() ? 1 : 0);
            c.add("replaceable", s.canBeReplaced() ? 1 : 0);
            c.add("hardness", s.getDestroySpeed(g, o));
            c.add("needs_tool", s.requiresCorrectToolForDrops() ? 1 : 0);
            c.add("light", s.getLightEmission());
            c.add("signal", s.isSignalSource() ? 1 : 0);
            c.add("block_entity", s.hasBlockEntity() ? 1 : 0);
            c.add("map_color", s.getMapColor(g, o).col);
            c.add("water", f.is(FluidTags.WATER) ? 1 : 0);
            c.add("lava", f.is(FluidTags.LAVA) ? 1 : 0);
            c.add("fluid_level", f.getAmount());
            c.add("waterlogged", s.hasProperty(BlockStateProperties.WATERLOGGED) && s.getValue(BlockStateProperties.WATERLOGGED) ? 1 : 0);
        }
        JsonObject out = c.json();
        out.add("block", block);
        return out;
    }

    private static JsonObject items() {
        Cols c = new Cols();
        JsonArray names = new JsonArray(), tags = new JsonArray(), tools = new JsonArray();
        List<BlockState> refs = TOOL_REFS.stream()
                .map(n -> BuiltInRegistries.BLOCK.getValue(Identifier.withDefaultNamespace(n)).defaultBlockState()).toList();
        for (Item item : BuiltInRegistries.ITEM) {
            ItemStack st = new ItemStack(item);
            names.add(key(BuiltInRegistries.ITEM.getKey(item)));
            tags.add(tags(BuiltInRegistries.ITEM.wrapAsHolder(item).tags()));
            ItemAttributeModifiers mods = st.getOrDefault(DataComponents.ATTRIBUTE_MODIFIERS, ItemAttributeModifiers.EMPTY);
            FoodProperties food = st.get(DataComponents.FOOD);
            Consumable eat = st.get(DataComponents.CONSUMABLE);
            Equippable eq = st.get(DataComponents.EQUIPPABLE);
            EquipmentSlot slot = eq != null ? eq.slot() : EquipmentSlot.MAINHAND;
            c.add("max_stack", st.getMaxStackSize());
            c.add("max_damage", st.getMaxDamage());
            c.add("attack_damage", r3(mods.compute(Attributes.ATTACK_DAMAGE, 1, EquipmentSlot.MAINHAND)));
            c.add("attack_speed", r3(mods.compute(Attributes.ATTACK_SPEED, 4, EquipmentSlot.MAINHAND)));
            c.add("blocks_attacks", st.has(DataComponents.BLOCKS_ATTACKS) ? 1 : 0);
            c.add("weapon", st.has(DataComponents.WEAPON) ? 1 : 0);
            c.add("tool", st.has(DataComponents.TOOL) ? 1 : 0);
            c.add("nutrition", food != null ? food.nutrition() : 0);
            c.add("saturation", food != null ? r3(food.saturation()) : 0);
            c.add("consume_seconds", eat != null ? r3(eat.consumeSeconds()) : 0);
            c.add("equip_slot", eq != null ? slot.ordinal() + 1 : 0);
            c.add("armor", r3(mods.compute(Attributes.ARMOR, 0, slot)));
            c.add("toughness", r3(mods.compute(Attributes.ARMOR_TOUGHNESS, 0, slot)));
            c.add("knockback_resistance", r3(mods.compute(Attributes.KNOCKBACK_RESISTANCE, 0, slot)));
            c.add("rarity", st.getRarity().ordinal());
            c.add("places", item instanceof BlockItem bi ? Block.getId(bi.getBlock().defaultBlockState()) : -1);
            JsonArray tool = new JsonArray();
            for (BlockState ref : refs) {
                tool.add(r3(st.getDestroySpeed(ref)));
                tool.add(st.isCorrectToolForDrops(ref) ? 1 : 0);
            }
            tools.add(tool);
        }
        JsonObject o = c.json();
        o.add("names", names);
        o.add("tags", tags);
        o.add("tool", tools);
        return o;
    }

    @SuppressWarnings("unchecked")
    private static JsonObject entities() {
        Cols c = new Cols();
        JsonArray names = new JsonArray(), tags = new JsonArray();
        List<Holder<Attribute>> attrs = List.of(Attributes.MAX_HEALTH, Attributes.ATTACK_DAMAGE, Attributes.MOVEMENT_SPEED,
                Attributes.ARMOR, Attributes.FOLLOW_RANGE);
        List<String> attrNames = List.of("max_health", "attack_damage", "movement_speed", "armor", "follow_range");
        for (EntityType<?> type : BuiltInRegistries.ENTITY_TYPE) {
            names.add(key(BuiltInRegistries.ENTITY_TYPE.getKey(type)));
            tags.add(tags(BuiltInRegistries.ENTITY_TYPE.wrapAsHolder(type).tags()));
            c.add("category", type.getCategory().ordinal());
            c.add("width", r3(type.getWidth()));
            c.add("height", r3(type.getHeight()));
            c.add("fire_immune", type.fireImmune() ? 1 : 0);
            AttributeSupplier sup = DefaultAttributes.hasSupplier(type)
                    ? DefaultAttributes.getSupplier((EntityType<? extends LivingEntity>) type) : null;
            for (int i = 0; i < attrs.size(); i++) {
                double v = 0;
                if (sup != null && sup.hasAttribute(attrs.get(i))) v = sup.getBaseValue(attrs.get(i));
                c.add(attrNames.get(i), r3(v));
            }
        }
        JsonObject o = c.json();
        o.add("names", names);
        o.add("tags", tags);
        return o;
    }

    private static JsonObject effects() {
        Cols c = new Cols();
        JsonArray names = new JsonArray();
        for (MobEffect e : BuiltInRegistries.MOB_EFFECT) {
            names.add(key(BuiltInRegistries.MOB_EFFECT.getKey(e)));
            c.add("category", e.getCategory().ordinal());
            c.add("color", e.getColor());
        }
        JsonObject o = c.json();
        o.add("names", names);
        return o;
    }

    static String key(Identifier id) {
        if (id == null) return "";
        return id.getNamespace().equals("minecraft") ? id.getPath() : id.toString();
    }

    private static <T> JsonArray tags(Stream<TagKey<T>> tags) {
        return strings(tags.map(k -> key(k.location())).sorted());
    }

    static JsonArray strings(Stream<String> s) {
        JsonArray a = new JsonArray();
        s.forEach(a::add);
        return a;
    }

    static double r3(double x) {
        return Math.round(x * 1000) / 1000.0;
    }

    /** Named number columns, one value per row. */
    private static final class Cols {
        final Map<String, JsonArray> cols = new LinkedHashMap<>();

        void add(String name, Number v) {
            cols.computeIfAbsent(name, k -> new JsonArray()).add(v);
        }

        JsonObject json() {
            JsonObject o = new JsonObject();
            JsonObject c = new JsonObject();
            cols.forEach(c::add);
            o.add("cols", c);
            return o;
        }
    }
}
