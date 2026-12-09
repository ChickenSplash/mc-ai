package dev.chickensplash.mcai;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import java.lang.reflect.Field;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Base64;
import java.util.Comparator;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Holder;
import net.minecraft.core.component.DataComponents;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.core.registries.Registries;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.server.level.ServerPlayerGameMode;
import net.minecraft.tags.FluidTags;
import net.minecraft.util.Mth;
import net.minecraft.world.damagesource.DamageSource;
import net.minecraft.world.effect.MobEffectInstance;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.entity.item.ItemEntity;
import net.minecraft.world.entity.monster.Creeper;
import net.minecraft.world.entity.npc.villager.VillagerData;
import net.minecraft.world.entity.npc.villager.VillagerDataHolder;
import net.minecraft.world.inventory.AbstractContainerMenu;
import net.minecraft.world.inventory.AbstractFurnaceMenu;
import net.minecraft.world.inventory.AnvilMenu;
import net.minecraft.world.inventory.EnchantmentMenu;
import net.minecraft.world.inventory.MerchantMenu;
import net.minecraft.world.inventory.Slot;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.enchantment.Enchantment;
import net.minecraft.world.item.enchantment.ItemEnchantments;
import net.minecraft.world.item.trading.MerchantOffer;
import net.minecraft.world.level.LightLayer;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.HitResult;
import net.minecraft.world.phys.Vec3;

/**
 * Snapshot (spec v2) of any player, a bot or a person being recorded, so both look the same to
 * the network. Blocks, items, entity types, effects and menus are given as registry ids, described
 * by the {@link Table}. Everything spatial is egocentric: the block grid is turned to the
 * player's nearest cardinal facing, and entity positions and velocity are (ahead, right, up).
 *
 * <p>Only blocks the player could see are filled in: a flood fill from the head and feet through
 * see-through blocks marks the open space it is in, and every block touching that space is
 * visible. Grid cells hold block state id + 1, and 0 where unseen.
 */
final class Observer {
    static final int VERSION = 3;
    /** Grid: dy from -5 to +5 around the feet, and 7 blocks each way ahead/behind and left/right. */
    static final int DOWN = 5, UP = 5, R = 7;
    static final int H = DOWN + UP + 1, W = 2 * R + 1, N = H * W * W;
    static final int ENTITY_RANGE = 24, MAX_ENTITIES = 16, MAX_EFFECTS = 8, MAX_TRADES = 12;
    /** Menu type for a menu with no registered type: a horse's, llama's or other mount's inventory. */
    static final int MOUNT_MENU = -2;
    static final double REACH = 4.5, ENTITY_REACH = 3.0;

    private static final int[] FX = {0, -1, 0, 1}, FZ = {1, 0, -1, 0};

    /** Per-player state kept between snapshots: events since the last one, and hurt timing. */
    static final class Track {
        /** Positions this player placed a block in (oldest dropped past this many). */
        static final int OWN_PLACED_MAX = 4096;

        final List<Integer> broken = new ArrayList<>();
        /** Of {@link #broken}: blocks this player had placed there themselves. */
        final List<Integer> own = new ArrayList<>();
        /** Blocks placed since the last snapshot: {state id, x, y, z}. */
        final List<int[]> placed = new ArrayList<>();
        final Set<Long> ownPlaced = new LinkedHashSet<>();
        /** Results an enchanting table or anvil handed over since the last snapshot: [result, left, right]. */
        final List<JsonArray> enchanted = new ArrayList<>();
        int hurt;
        int prevHurtTime;
        int sinceHurt = 10_000;
        DamageSource lastDamage;

        /** Call every tick for each observed player. */
        void tick(ServerPlayer p) {
            if (p.hurtTime > prevHurtTime) {
                lastDamage = p.getLastDamageSource();
                hurt++;
                sinceHurt = 0;
            } else if (sinceHurt < 10_000) {
                sinceHurt++;
            }
            prevHurtTime = p.hurtTime;
        }

        void broke(BlockPos pos, int state) {
            broken.add(state);
            if (ownPlaced.remove(pos.asLong())) own.add(state);
        }

        void placed(BlockPos pos, int state) {
            placed.add(new int[] {state, pos.getX(), pos.getY(), pos.getZ()});
            ownPlaced.remove(pos.asLong());
            ownPlaced.add(pos.asLong());
            if (ownPlaced.size() > OWN_PLACED_MAX) {
                var it = ownPlaced.iterator();
                it.next();
                it.remove();
            }
        }

        void enchanted(ItemStack result, ItemStack left, ItemStack right) {
            JsonArray e = new JsonArray();
            e.add(stack(result));
            e.add(stack(left));
            e.add(stack(right));
            enchanted.add(e);
        }

        void reset() {
            enchanted.clear();
            broken.clear();
            own.clear();
            placed.clear();
            ownPlaced.clear();
            hurt = 0;
            prevHurtTime = 0;
            sinceHurt = 10_000;
            lastDamage = null;
        }
    }

    private Observer() {
    }

    static JsonObject observe(ServerPlayer p, Track track) {
        JsonObject o = new JsonObject();
        o.addProperty("v", VERSION);
        o.addProperty("alive", p.isAlive());
        if (!p.isAlive()) {
            o.add("ev", events(track));
            return o;
        }
        ServerLevel level = p.level();
        float yaw = Mth.wrapDegrees(p.getYRot());
        int facing = Math.floorMod(Math.round(yaw / 90f), 4);
        double yr = Math.toRadians(yaw);
        // Minecraft: yaw 0 faces +z and yaw grows turning right, towards -x.
        double ax = -Math.sin(yr), az = Math.cos(yr), rx = -Math.cos(yr), rz = -Math.sin(yr);

        o.add("pos", vec(p.getX(), p.getY(), p.getZ()));
        o.addProperty("yaw", yaw);
        o.addProperty("pitch", p.getXRot());
        o.addProperty("facing", facing);
        Vec3 v = p.getDeltaMovement();
        o.add("vel", vec(v.x * ax + v.z * az, v.x * rx + v.z * rz, v.y));
        o.add("s", self(p, level, track));
        Entity vehicle = p.getVehicle();
        if (vehicle != null) {
            // What the player rides, and how it moves (the player's own vel stays near 0 meanwhile).
            Vec3 vv = vehicle.getDeltaMovement();
            JsonArray j = new JsonArray();
            j.add(BuiltInRegistries.ENTITY_TYPE.getId(vehicle.getType()));
            j.add(Table.r3(vv.x * ax + vv.z * az));
            j.add(Table.r3(vv.x * rx + vv.z * rz));
            j.add(Table.r3(vv.y));
            o.add("vehicle", j);
        }
        o.add("dmg", track.lastDamage == null ? new JsonArray() : damage(track.lastDamage));
        o.add("effects", effects(p));
        grid(o, p, level, facing);
        o.add("inv", inventory(p));
        o.add("menu", menu(p));
        o.add("cursor", stack(p.containerMenu.getCarried()));
        o.add("ents", entities(p, level, ax, az, rx, rz));
        target(o, p, level);
        o.addProperty("mining", miningProgress(p, level));
        o.add("ev", events(track));
        return o;
    }

    private static JsonObject self(ServerPlayer p, ServerLevel level, Track track) {
        JsonObject s = new JsonObject();
        s.addProperty("ground", p.onGround());
        s.addProperty("water", p.isInWater());
        s.addProperty("eyes_in_water", p.isEyeInFluid(FluidTags.WATER));
        s.addProperty("lava", p.isInLava());
        s.addProperty("fire", p.isOnFire());
        s.addProperty("climbing", p.onClimbable());
        s.addProperty("gliding", p.isFallFlying());
        s.addProperty("frozen", Table.r3(Math.min(1f, p.getTicksFrozen() / 140f)));
        s.addProperty("health", p.getHealth());
        s.addProperty("max_health", p.getMaxHealth());
        s.addProperty("absorption", p.getAbsorptionAmount());
        s.addProperty("food", p.getFoodData().getFoodLevel());
        s.addProperty("saturation", p.getFoodData().getSaturationLevel());
        s.addProperty("air", p.getAirSupply());
        s.addProperty("max_air", p.getMaxAirSupply());
        s.addProperty("armor", p.getArmorValue());
        s.addProperty("fall", p.fallDistance);
        s.addProperty("hurt_time", p.hurtTime);
        s.addProperty("since_hurt", track.sinceHurt);
        s.addProperty("attack_strength", p.getAttackStrengthScale(0f));
        s.addProperty("using", p.isUsingItem());
        s.addProperty("blocking", p.isBlocking());
        s.addProperty("sneaking", p.isShiftKeyDown());
        s.addProperty("sprinting", p.isSprinting());
        s.addProperty("flying", p.getAbilities().flying);
        s.addProperty("slot", p.getInventory().getSelectedSlot());
        s.addProperty("xp_level", p.experienceLevel);
        s.addProperty("xp_progress", Table.r3(p.experienceProgress));
        s.addProperty("riding", p.isPassenger());
        s.addProperty("mode", p.gameMode().getName());
        s.addProperty("time", level.getOverworldClockTime() % 24000);
        s.addProperty("raining", level.isRaining());
        s.addProperty("thundering", level.isThundering());
        s.addProperty("dimension", Table.key(level.dimension().identifier()));
        Holder<Biome> biome = level.getBiome(p.blockPosition());
        s.addProperty("biome", biome.unwrapKey().map(k -> Table.key(k.identifier())).orElse(""));
        s.addProperty("temperature", Table.r3(biome.value().getBaseTemperature()));
        return s;
    }

    /** The last damage: its type, then its type's tags. */
    private static JsonArray damage(DamageSource src) {
        JsonArray a = new JsonArray();
        a.add(src.typeHolder().unwrapKey().map(k -> Table.key(k.identifier())).orElse(""));
        src.typeHolder().tags().map(k -> Table.key(k.location())).sorted().forEach(a::add);
        return a;
    }

    /** Up to 8 active effects: [effect id, amplifier, seconds left (-1 infinite)]. */
    private static JsonArray effects(ServerPlayer p) {
        JsonArray a = new JsonArray();
        for (MobEffectInstance e : p.getActiveEffects()) {
            if (a.size() >= MAX_EFFECTS) break;
            JsonArray j = new JsonArray();
            j.add(BuiltInRegistries.MOB_EFFECT.getId(e.getEffect().value()));
            j.add(e.getAmplifier());
            j.add(e.isInfiniteDuration() ? -1 : e.getDuration() / 20);
            a.add(j);
        }
        return a;
    }

    private static JsonObject events(Track track) {
        JsonObject ev = new JsonObject();
        JsonArray b = new JsonArray();
        track.broken.forEach(b::add);
        track.broken.clear();
        ev.add("broken", b);
        JsonArray own = new JsonArray();
        track.own.forEach(own::add);
        track.own.clear();
        ev.add("own", own);
        JsonArray placed = new JsonArray();
        for (int[] q : track.placed) {
            JsonArray e = new JsonArray();
            for (int v : q) e.add(v);
            placed.add(e);
        }
        track.placed.clear();
        ev.add("placed", placed);
        JsonArray enchanted = new JsonArray();
        track.enchanted.forEach(enchanted::add);
        track.enchanted.clear();
        ev.add("enchanted", enchanted);
        ev.addProperty("hurt", track.hurt);
        track.hurt = 0;
        return ev;
    }

    private static int idx(int y, int a, int b) {
        return (y * W + a) * W + b;
    }

    private static void grid(JsonObject o, ServerPlayer p, ServerLevel level, int facing) {
        BlockPos feet = p.blockPosition();
        int fx = FX[facing], fz = FZ[facing], rx = -fz, rz = fx;
        BlockState[] states = new BlockState[N];
        BlockPos[] positions = new BlockPos[N];
        boolean[] open = new boolean[N];
        for (int y = 0; y < H; y++)
            for (int a = 0; a < W; a++)
                for (int b = 0; b < W; b++) {
                    int da = a - R, db = b - R;
                    BlockPos pos = feet.offset(da * fx + db * rx, y - DOWN, da * fz + db * rz);
                    int i = idx(y, a, b);
                    BlockState st = level.getBlockState(pos);
                    states[i] = st;
                    positions[i] = pos;
                    open[i] = !st.canOcclude() && !st.getFluidState().is(FluidTags.LAVA);
                }
        // Flood fill the open space the player is in, from the feet and head.
        boolean[] reached = new boolean[N];
        ArrayDeque<Integer> queue = new ArrayDeque<>();
        for (int dy = 0; dy <= 1; dy++) {
            int i = idx(DOWN + dy, R, R);
            reached[i] = true;
            queue.add(i);
        }
        int[][] steps = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
        boolean[] visible = new boolean[N];
        while (!queue.isEmpty()) {
            int i = queue.poll();
            visible[i] = true;
            int y = i / (W * W), a = (i / W) % W, b = i % W;
            for (int[] d : steps) {
                int ny = y + d[0], na = a + d[1], nb = b + d[2];
                if (ny < 0 || ny >= H || na < 0 || na >= W || nb < 0 || nb >= W) continue;
                int j = idx(ny, na, nb);
                visible[j] = true;
                if (open[j] && !reached[j]) {
                    reached[j] = true;
                    queue.add(j);
                }
            }
        }
        ByteBuffer ids = ByteBuffer.allocate(N * 2).order(ByteOrder.LITTLE_ENDIAN);
        byte[] light = new byte[N];
        for (int i = 0; i < N; i++) {
            if (!visible[i]) {
                ids.putShort((short) 0);
                continue;
            }
            ids.putShort((short) (Block.getId(states[i]) + 1));
            int bl = level.getBrightness(LightLayer.BLOCK, positions[i]);
            int sl = level.getBrightness(LightLayer.SKY, positions[i]);
            light[i] = (byte) ((bl << 4) | sl);
        }
        JsonObject g = new JsonObject();
        JsonArray shape = new JsonArray();
        shape.add(H);
        shape.add(W);
        shape.add(W);
        g.add("shape", shape);
        g.addProperty("blocks", Base64.getEncoder().encodeToString(ids.array()));
        g.addProperty("light", Base64.getEncoder().encodeToString(light));
        o.add("grid", g);
    }

    /** 41 slots: 0-35 main (0-8 the hotbar), 36-39 armour feet to head, 40 off hand. */
    private static JsonArray inventory(ServerPlayer p) {
        JsonArray inv = new JsonArray();
        for (int i = 0; i < 36; i++) inv.add(stack(p.getInventory().getItem(i)));
        for (EquipmentSlot e : new EquipmentSlot[]{EquipmentSlot.FEET, EquipmentSlot.LEGS, EquipmentSlot.CHEST, EquipmentSlot.HEAD})
            inv.add(stack(p.getItemBySlot(e)));
        inv.add(stack(p.getOffhandItem()));
        return inv;
    }

    /**
     * The open menu's own slots (action slots 1-54).
     * <ul>
     *   <li>type: menu id; -1 the player's own inventory screen with its 2x2 crafting grid; -2
     *       ({@link #MOUNT_MENU}) a mount's inventory, which has no registered type.
     *   <li>slots: its own slots as stacks.
     *   <li>data, up to 4 numbers, roughly 0-1: furnace [cooking, fuel left]; enchanting table
     *       [level cost of options 1-3 / 30]; anvil [XP level cost / 40]; villager [its level / 5].
     *   <li>enchants (enchanting table): per option, [level cost, hinted enchantment, its level],
     *       cost 0 where there is no option.
     *   <li>trades (villager or wandering trader, up to 12, in the list's order): [cost A, cost B,
     *       result, sold out, uses, max uses], the costs as currently priced.
     * </ul>
     */
    private static JsonObject menu(ServerPlayer p) {
        AbstractContainerMenu m = p.containerMenu;
        JsonObject o = new JsonObject();
        o.addProperty("type", menuType(p, m));
        JsonArray slots = new JsonArray();
        for (Slot s : m.slots)
            if (!Inputs.own(p, s) && slots.size() < Inputs.MENU_SLOTS) slots.add(stack(s.getItem()));
        o.add("slots", slots);
        JsonArray data = new JsonArray();
        if (m instanceof AbstractFurnaceMenu f) {
            data.add(Table.r3(f.getBurnProgress()));
            data.add(Table.r3(f.getLitProgress()));
        } else if (m instanceof EnchantmentMenu e) {
            JsonArray offers = new JsonArray();
            var enchantments = p.level().registryAccess().lookupOrThrow(Registries.ENCHANTMENT).asHolderIdMap();
            for (int i = 0; i < 3; i++) {
                data.add(Table.r3(e.costs[i] / 30.0));
                JsonArray j = new JsonArray();
                j.add(e.costs[i]);
                Holder<Enchantment> clue = e.enchantClue[i] >= 0 ? enchantments.byId(e.enchantClue[i]) : null;
                j.add(clue == null ? "" : clue.unwrapKey().map(k -> Table.key(k.identifier())).orElse(""));
                j.add(Math.max(0, e.levelClue[i]));
                offers.add(j);
            }
            o.add("enchants", offers);
        } else if (m instanceof AnvilMenu a) {
            data.add(Table.r3(a.getCost() / 40.0));
        } else if (m instanceof MerchantMenu mm) {
            data.add(Table.r3(mm.getTraderLevel() / 5.0));
            JsonArray trades = new JsonArray();
            for (MerchantOffer offer : mm.getOffers()) {
                if (trades.size() >= MAX_TRADES) break;
                JsonArray t = new JsonArray();
                t.add(stack(offer.getCostA()));
                t.add(stack(offer.getCostB()));
                t.add(stack(offer.getResult()));
                t.add(offer.isOutOfStock() ? 1 : 0);
                t.add(offer.getUses());
                t.add(offer.getMaxUses());
                trades.add(t);
            }
            o.add("trades", trades);
        }
        o.add("data", data);
        return o;
    }

    /** The menu's registry id, -1 for the player's own inventory, -2 for one with no type. */
    static int menuType(ServerPlayer p, AbstractContainerMenu m) {
        if (m == p.inventoryMenu) return -1;
        try {
            return BuiltInRegistries.MENU.getId(m.getType());
        } catch (UnsupportedOperationException e) {
            // Mount inventories (horse, donkey, llama, camel, nautilus) are made without a type,
            // and the game throws rather than return null.
            return MOUNT_MENU;
        }
    }

    /**
     * [item id, count, durability left 0-1 (1 if it has none)] plus {enchantment: level} if any:
     * those on the item and, for an enchanted book, those stored in it.
     */
    static JsonArray stack(ItemStack st) {
        JsonArray a = new JsonArray();
        a.add(BuiltInRegistries.ITEM.getId(st.getItem()));
        a.add(st.getCount());
        a.add(st.isDamageableItem() && st.getMaxDamage() > 0
                ? Table.r3(1f - (float) st.getDamageValue() / st.getMaxDamage()) : 1f);
        ItemEnchantments ench = st.getOrDefault(DataComponents.ENCHANTMENTS, ItemEnchantments.EMPTY);
        ItemEnchantments stored = st.getOrDefault(DataComponents.STORED_ENCHANTMENTS, ItemEnchantments.EMPTY);
        if (!ench.isEmpty() || !stored.isEmpty()) {
            JsonObject e = new JsonObject();
            for (ItemEnchantments set : List.of(ench, stored))
                for (var entry : set.entrySet())
                    e.addProperty(entry.getKey().unwrapKey().map(k -> Table.key(k.identifier())).orElse(""), entry.getIntValue());
            a.add(e);
        }
        return a;
    }

    /**
     * Nearest entities: [type id, held item id, dropped item id, dropped count, ahead, right, up,
     * vel ahead, vel right, vel up, distance, health, max health, line of sight, special,
     * targeting me, on fire, baby, villager profession id + 1 (0 none), villager level (0 none)].
     */
    private static JsonArray entities(ServerPlayer p, ServerLevel level, double ax, double az, double rx, double rz) {
        AABB box = p.getBoundingBox().inflate(ENTITY_RANGE);
        List<Entity> found = level.getEntities(p, box, e -> e.isAlive() && e.distanceTo(p) <= ENTITY_RANGE);
        found.sort(Comparator.comparingDouble(e -> e.distanceToSqr(p)));
        JsonArray out = new JsonArray();
        for (Entity e : found) {
            if (out.size() >= MAX_ENTITIES) break;
            double dx = e.getX() - p.getX(), dy = e.getY() - p.getY(), dz = e.getZ() - p.getZ();
            Vec3 ev = e.getDeltaMovement();
            LivingEntity le = e instanceof LivingEntity l ? l : null;
            ItemStack dropped = e instanceof ItemEntity ie ? ie.getItem() : ItemStack.EMPTY;
            JsonArray j = new JsonArray();
            j.add(BuiltInRegistries.ENTITY_TYPE.getId(e.getType()));
            j.add(le != null ? BuiltInRegistries.ITEM.getId(le.getMainHandItem().getItem()) : 0);
            j.add(BuiltInRegistries.ITEM.getId(dropped.getItem()));
            j.add(dropped.getCount());
            j.add(Table.r3(dx * ax + dz * az));
            j.add(Table.r3(dx * rx + dz * rz));
            j.add(Table.r3(dy));
            j.add(Table.r3(ev.x * ax + ev.z * az));
            j.add(Table.r3(ev.x * rx + ev.z * rz));
            j.add(Table.r3(ev.y));
            j.add(Table.r3(Math.sqrt(dx * dx + dy * dy + dz * dz)));
            j.add(le != null ? Table.r3(le.getHealth()) : 0);
            j.add(le != null ? Table.r3(le.getMaxHealth()) : 0);
            j.add(p.hasLineOfSight(e) ? 1 : 0);
            // Creeper: fuse 0-1. Anything else: 1 while drawing a bow, eating or blocking.
            j.add(e instanceof Creeper c ? Table.r3(c.getSwelling(1f)) : le != null && le.isUsingItem() ? 1 : 0);
            j.add(e instanceof Mob m && m.getTarget() == p ? 1 : 0);
            j.add(e.isOnFire() ? 1 : 0);
            j.add(le != null && le.isBaby() ? 1 : 0);
            VillagerData vd = e instanceof VillagerDataHolder h ? h.getVillagerData() : null;
            j.add(vd != null ? BuiltInRegistries.VILLAGER_PROFESSION.getId(vd.profession().value()) + 1 : 0);
            j.add(vd != null ? vd.level() : 0);
            out.add(j);
        }
        return out;
    }

    /**
     * target: [block state id + 1, block distance, face 1-6, entity type id + 1, entity distance],
     * 0 where nothing. tools: for each hotbar slot, [ticks to break the targeted block with it
     * (-1 unbreakable), whether it would drop].
     */
    private static void target(JsonObject o, ServerPlayer p, ServerLevel level) {
        Vec3 eye = p.getEyePosition();
        Vec3 look = p.getViewVector(1f);
        JsonArray t = new JsonArray(), tools = new JsonArray();
        HitResult hit = p.pick(REACH, 1f, false);
        double blockDist = REACH + 1;
        if (hit instanceof BlockHitResult bh && hit.getType() == HitResult.Type.BLOCK) {
            BlockPos bp = bh.getBlockPos();
            BlockState st = level.getBlockState(bp);
            blockDist = eye.distanceTo(bh.getLocation());
            t.add(Block.getId(st) + 1);
            t.add(Table.r3(blockDist));
            t.add(bh.getDirection().ordinal() + 1);
            float hardness = st.getDestroySpeed(level, bp);
            for (int i = 0; i < 9; i++) {
                ItemStack tool = p.getInventory().getItem(i);
                boolean drops = !st.requiresCorrectToolForDrops() || tool.isCorrectToolForDrops(st);
                JsonArray j = new JsonArray();
                if (hardness < 0) j.add(-1);
                else if (hardness == 0) j.add(1);
                else j.add((int) Math.ceil(hardness * (drops ? 30 : 100) / tool.getDestroySpeed(st)));
                j.add(drops ? 1 : 0);
                tools.add(j);
            }
        } else {
            t.add(0);
            t.add(0);
            t.add(0);
        }
        Vec3 end = eye.add(look.scale(ENTITY_REACH));
        Entity best = null;
        double bestDist = Math.min(ENTITY_REACH, blockDist);
        for (Entity e : level.getEntities(p, p.getBoundingBox().inflate(ENTITY_REACH + 1), e -> e.isAlive() && e.isPickable())) {
            var clip = e.getBoundingBox().inflate(e.getPickRadius()).clip(eye, end);
            if (clip.isPresent()) {
                double d = eye.distanceTo(clip.get());
                if (d < bestDist) {
                    bestDist = d;
                    best = e;
                }
            }
        }
        t.add(best == null ? 0 : BuiltInRegistries.ENTITY_TYPE.getId(best.getType()) + 1);
        t.add(best == null ? 0 : Table.r3(bestDist));
        o.add("target", t);
        o.add("tools", tools);
    }

    private static Field fDestroying, fDestroyPos, fDestroyStart, fGameTicks;

    /** Fraction of the block being mined so far, from the vanilla game mode (works for bot and person). */
    static float miningProgress(ServerPlayer p, ServerLevel level) {
        try {
            if (fDestroying == null) {
                fDestroying = field("isDestroyingBlock");
                fDestroyPos = field("destroyPos");
                fDestroyStart = field("destroyProgressStart");
                fGameTicks = field("gameTicks");
            }
            ServerPlayerGameMode gm = p.gameMode;
            if (!fDestroying.getBoolean(gm)) return 0f;
            BlockPos pos = (BlockPos) fDestroyPos.get(gm);
            int ticks = fGameTicks.getInt(gm) - fDestroyStart.getInt(gm) + 1;
            BlockState st = level.getBlockState(pos);
            return Math.min(1f, st.getDestroyProgress(p, level, pos) * ticks);
        } catch (ReflectiveOperationException e) {
            return 0f;
        }
    }

    static boolean isDestroying(ServerPlayer p) {
        try {
            if (fDestroying == null) fDestroying = field("isDestroyingBlock");
            return fDestroying.getBoolean(p.gameMode);
        } catch (ReflectiveOperationException e) {
            return false;
        }
    }

    private static Field field(String name) throws NoSuchFieldException {
        Field f = ServerPlayerGameMode.class.getDeclaredField(name);
        f.setAccessible(true);
        return f;
    }

    static JsonArray vec(double x, double y, double z) {
        JsonArray a = new JsonArray();
        a.add(Table.r3(x));
        a.add(Table.r3(y));
        a.add(Table.r3(z));
        return a;
    }
}
