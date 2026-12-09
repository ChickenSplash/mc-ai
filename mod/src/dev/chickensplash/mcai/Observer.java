package dev.chickensplash.mcai;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import java.lang.reflect.Field;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Base64;
import java.util.Comparator;
import java.util.List;
import net.minecraft.core.BlockPos;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.server.level.ServerPlayerGameMode;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.entity.item.ItemEntity;
import net.minecraft.world.entity.monster.Creeper;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.LightLayer;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.HitResult;
import net.minecraft.world.phys.Vec3;

/**
 * Observation v1 of any player, the bot or a human being recorded, so both look the same to the
 * network. Everything spatial is egocentric: the block grid is turned to the player's nearest
 * cardinal facing, and entity positions and the player's velocity are given as (ahead, right, up)
 * from the exact yaw.
 *
 * <p>Only blocks the player could see are filled in: a flood fill from the head and feet through
 * see-through blocks marks the open space it is in, and every block touching that space is
 * visible. Everything else is 0 (unknown), so ores behind walls stay hidden, as for a person.
 */
final class Observer {
    /** Grid: dy from -5 to +5 around the feet, and 7 blocks each way ahead/behind and left/right. */
    static final int DOWN = 5, UP = 5, R = 7;
    static final int H = DOWN + UP + 1, W = 2 * R + 1, N = H * W * W;
    static final int ENTITY_RANGE = 24, MAX_ENTITIES = 16;
    static final double REACH = 4.5, ENTITY_REACH = 3.0;

    private static final int[] FX = {0, -1, 0, 1}, FZ = {1, 0, -1, 0};

    /** Per-player state kept between observations: events since the last one, and hurt timing. */
    static final class Track {
        final List<Integer> broken = new ArrayList<>();
        final List<Integer> hurt = new ArrayList<>();
        int prevHurtTime;
        int sinceHurt = 10_000;
        int lastDamage;
        int deposited;

        /** Call every tick for each observed player. */
        void tick(ServerPlayer p) {
            if (p.hurtTime > prevHurtTime) {
                lastDamage = Vocab.damage(p.getLastDamageSource());
                hurt.add(lastDamage);
                sinceHurt = 0;
            } else if (sinceHurt < 10_000) {
                sinceHurt++;
            }
            prevHurtTime = p.hurtTime;
        }

        void reset() {
            broken.clear();
            hurt.clear();
            prevHurtTime = 0;
            sinceHurt = 10_000;
            lastDamage = 0;
            deposited = 0;
        }
    }

    private Observer() {
    }

    static JsonObject observe(ServerPlayer p, Track track) {
        JsonObject o = new JsonObject();
        o.addProperty("v", 1);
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

        JsonObject s = new JsonObject();
        s.addProperty("ground", p.onGround());
        s.addProperty("water", p.isInWater());
        s.addProperty("lava", p.isInLava());
        s.addProperty("fire", p.isOnFire());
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
        s.addProperty("last_damage", track.lastDamage);
        s.addProperty("attack_strength", p.getAttackStrengthScale(0f));
        s.addProperty("using", p.isUsingItem());
        s.addProperty("blocking", p.isBlocking());
        s.addProperty("sneaking", p.isShiftKeyDown());
        s.addProperty("sprinting", p.isSprinting());
        s.addProperty("slot", p.getInventory().getSelectedSlot());
        s.addProperty("time", level.getOverworldClockTime() % 24000);
        o.add("s", s);

        grid(o, p, level, facing);
        o.add("inv", inventory(p));
        o.add("ents", entities(p, level, ax, az, rx, rz));
        target(o, p, level);
        o.addProperty("mining", miningProgress(p, level));
        o.add("ev", events(track));
        return o;
    }

    private static JsonObject events(Track track) {
        JsonObject ev = new JsonObject();
        JsonArray b = new JsonArray(), h = new JsonArray();
        track.broken.forEach(b::add);
        track.hurt.forEach(h::add);
        track.broken.clear();
        track.hurt.clear();
        ev.add("broken", b);
        ev.add("hurt", h);
        ev.addProperty("deposited", track.deposited);
        track.deposited = 0;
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
                    open[i] = !st.canOcclude() && !st.getFluidState().is(net.minecraft.tags.FluidTags.LAVA);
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
        byte[] ids = new byte[N], light = new byte[N];
        for (int i = 0; i < N; i++) {
            if (!visible[i]) continue;
            ids[i] = (byte) Vocab.block(states[i], level, positions[i]);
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
        g.addProperty("blocks", Base64.getEncoder().encodeToString(ids));
        g.addProperty("light", Base64.getEncoder().encodeToString(light));
        o.add("grid", g);
    }

    /** 41 slots: 0-35 main (0-8 the hotbar), 36-39 armour feet to head, 40 off hand. */
    private static JsonArray inventory(ServerPlayer p) {
        JsonArray inv = new JsonArray();
        for (int i = 0; i < 36; i++) inv.add(slot(p.getInventory().getItem(i)));
        for (EquipmentSlot e : new EquipmentSlot[]{EquipmentSlot.FEET, EquipmentSlot.LEGS, EquipmentSlot.CHEST, EquipmentSlot.HEAD})
            inv.add(slot(p.getItemBySlot(e)));
        inv.add(slot(p.getOffhandItem()));
        return inv;
    }

    private static JsonArray slot(ItemStack st) {
        JsonArray a = new JsonArray();
        a.add(Vocab.item(st));
        a.add(st.getCount());
        a.add(st.isDamageableItem() && st.getMaxDamage() > 0
                ? Math.round(1000f * (1f - (float) st.getDamageValue() / st.getMaxDamage())) / 1000f : 1f);
        return a;
    }

    private static JsonArray entities(ServerPlayer p, ServerLevel level, double ax, double az, double rx, double rz) {
        AABB box = p.getBoundingBox().inflate(ENTITY_RANGE);
        List<Entity> found = level.getEntities(p, box, e -> e.isAlive() && e.distanceTo(p) <= ENTITY_RANGE);
        found.sort(Comparator.comparingDouble(e -> e.distanceToSqr(p)));
        JsonArray out = new JsonArray();
        for (Entity e : found) {
            if (out.size() >= MAX_ENTITIES) break;
            double dx = e.getX() - p.getX(), dy = e.getY() - p.getY(), dz = e.getZ() - p.getZ();
            Vec3 ev = e.getDeltaMovement();
            JsonArray j = new JsonArray();
            j.add(Vocab.entity(e));
            j.add(e instanceof ItemEntity ie ? Vocab.item(ie.getItem()) : 0);
            j.add(r3(dx * ax + dz * az));
            j.add(r3(dx * rx + dz * rz));
            j.add(r3(dy));
            j.add(r3(ev.x * ax + ev.z * az));
            j.add(r3(ev.x * rx + ev.z * rz));
            j.add(r3(ev.y));
            j.add(r3(Math.sqrt(dx * dx + dy * dy + dz * dz)));
            j.add(e instanceof LivingEntity le ? r3(le.getHealth()) : 0);
            j.add(e instanceof LivingEntity le ? r3(le.getMaxHealth()) : 0);
            j.add(p.hasLineOfSight(e) ? 1 : 0);
            // Creeper: fuse 0-1. Anything else: 1 while drawing a bow, eating or blocking.
            double special = e instanceof Creeper c ? c.getSwelling(1f) : e instanceof LivingEntity le && le.isUsingItem() ? 1 : 0;
            j.add(r3(special));
            j.add(e instanceof Mob m && m.getTarget() == p ? 1 : 0);
            out.add(j);
        }
        return out;
    }

    /** [block category, block distance, face 1-6, entity category, entity distance]; 0 where nothing. */
    private static void target(JsonObject o, ServerPlayer p, ServerLevel level) {
        Vec3 eye = p.getEyePosition();
        Vec3 look = p.getViewVector(1f);
        JsonArray t = new JsonArray();
        HitResult hit = p.pick(REACH, 1f, false);
        double blockDist = REACH + 1;
        if (hit instanceof BlockHitResult bh && hit.getType() == HitResult.Type.BLOCK) {
            BlockPos bp = bh.getBlockPos();
            blockDist = eye.distanceTo(bh.getLocation());
            t.add(Vocab.block(level.getBlockState(bp), level, bp));
            t.add(r3(blockDist));
            t.add(bh.getDirection().ordinal() + 1);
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
        t.add(best == null ? 0 : Vocab.entity(best));
        t.add(best == null ? 0 : r3(bestDist));
        o.add("target", t);
    }

    private static Field fDestroying, fDestroyPos, fDestroyStart, fGameTicks;

    /** Fraction of the block being mined so far, from the vanilla game mode (works for bot and human). */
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

    private static double r3(double x) {
        return Math.round(x * 1000) / 1000.0;
    }

    static JsonArray vec(double x, double y, double z) {
        JsonArray a = new JsonArray();
        a.add(r3(x));
        a.add(r3(y));
        a.add(r3(z));
        return a;
    }
}
