package dev.chickensplash.mcai;

import com.google.gson.JsonObject;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.io.Writer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.HashMap;
import java.util.Iterator;
import java.util.Locale;
import java.util.Map;
import java.util.UUID;
import java.util.zip.GZIPOutputStream;
import net.minecraft.core.BlockPos;
import net.minecraft.network.chat.Component;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.player.Input;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;

/**
 * Records a human playing, as demonstrations for behaviour cloning. In chat:
 * <ul>
 *   <li>{@code !rec mine}: survival, full health, the "mine" kit, a random underground spot (as
 *       the bot's episodes start), then records until {@code !rec stop} or death.
 *   <li>{@code !rec mine here}: the same, but where you stand with what you carry.
 *   <li>{@code !rec stop} saves, {@code !rec discard} throws the recording away.
 * </ul>
 * Every {@link #FRAME_SKIP} ticks it writes the observation (exactly as the bot gets it) and what
 * you did over the next {@link #FRAME_SKIP} ticks, in the bot's action format, one JSON line each,
 * to {@code /demos/<task>/<time>-<player>.jsonl.gz}.
 */
final class Recorder {
    static final int FRAME_SKIP = 4;
    static final Path DIR = Path.of(System.getenv().getOrDefault("MC_AI_DEMOS", "/demos"));

    private final Map<UUID, Observer.Track> tracks;
    private final Map<UUID, Session> sessions = new HashMap<>();

    Recorder(Map<UUID, Observer.Track> tracks) {
        this.tracks = tracks;
    }

    private static final class Session {
        String task;
        Path path;
        Writer out;
        Observer.Track track;
        JsonObject pending;
        long steps;
        int startTick;
        // The current window.
        int ticks, forward, strafe;
        boolean jump, sneak, sprint, destroying, using, usedItem, opened;
        float yaw, pitch;
        int slot, hurtMobAt;
        // Last tick, for spotting items used up and containers opened.
        Item mainItem, offItem;
        int mainCount, offCount, lastSlot;
        boolean menuOpen;
    }

    /** Returns true if the message was a recorder command. */
    boolean onChat(MinecraftServer server, ServerPlayer p, String text) {
        if (!text.startsWith("!rec")) return false;
        String[] a = text.trim().split("\\s+");
        Session s = sessions.get(p.getUUID());
        if (a.length < 2) {
            tell(p, "!rec <task> [here] · !rec stop · !rec discard");
        } else if (a[1].equals("stop")) {
            if (s != null) finish(server, p, s, "stop");
        } else if (a[1].equals("discard")) {
            if (s != null) {
                close(s);
                sessions.remove(p.getUUID());
                try {
                    Files.deleteIfExists(s.path);
                } catch (IOException ignored) {
                }
                tell(p, "Recording discarded");
            }
        } else if (s != null) {
            tell(p, "Already recording " + s.task + ": !rec stop first");
        } else {
            start(server, p, a[1], a.length > 2 && a[2].equals("here"));
        }
        return true;
    }

    private void start(MinecraftServer server, ServerPlayer p, String task, boolean here) {
        Session s = new Session();
        s.task = task.replaceAll("[^a-z0-9_]", "");
        String name = p.getGameProfile().name();
        String stamp = LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyyMMdd-HHmmss"));
        s.path = DIR.resolve(s.task).resolve(stamp + "-" + name + ".jsonl.gz");
        try {
            Files.createDirectories(s.path.getParent());
            s.out = new OutputStreamWriter(new GZIPOutputStream(Files.newOutputStream(s.path)), StandardCharsets.UTF_8);
        } catch (IOException e) {
            tell(p, "Cannot record: " + e.getMessage());
            return;
        }
        Gym.run(server, "gamemode survival " + name);
        if (!here) {
            ServerLevel level = p.level();
            BlockPos at = Scenario.underground(level, level.getRandom(), Gym.SPAWN_RADIUS, -58, -58, 2);
            Scenario.kit(server, p, s.task);
            float yaw = level.getRandom().nextFloat() * 360f - 180f;
            Gym.run(server, String.format(Locale.ROOT, "tp %s %.1f %d %.1f %.1f 0", name, at.getX() + 0.5, at.getY(), at.getZ() + 0.5, yaw));
        }
        Scenario.heal(p);
        s.track = tracks.computeIfAbsent(p.getUUID(), k -> new Observer.Track());
        s.track.reset();
        s.startTick = server.getTickCount();
        JsonObject meta = new JsonObject();
        meta.addProperty("task", s.task);
        meta.addProperty("player", name);
        meta.addProperty("frame_skip", FRAME_SKIP);
        meta.addProperty("obs_version", 1);
        meta.addProperty("here", here);
        JsonObject line = new JsonObject();
        line.add("meta", meta);
        if (!write(s, line)) return;
        sessions.put(p.getUUID(), s);
        // The teleport applies on the next tick, so the first observation is taken then.
        s.pending = null;
        tell(p, "Recording " + s.task + (here ? " here" : "") + ": !rec stop when done");
    }

    void tick(MinecraftServer server) {
        Iterator<Map.Entry<UUID, Session>> it = sessions.entrySet().iterator();
        while (it.hasNext()) {
            Map.Entry<UUID, Session> e = it.next();
            Session s = e.getValue();
            ServerPlayer p = server.getPlayerList().getPlayer(e.getKey());
            if (p == null) {
                endLine(s, null, "left");
                close(s);
                it.remove();
                continue;
            }
            s.track.tick(p);
            if (!p.isAlive()) {
                endLine(s, p, "death");
                close(s);
                it.remove();
                tell(p, "Recording saved (died) · " + s.steps + " steps");
                continue;
            }
            if (s.pending == null) {
                s.pending = Observer.observe(p, s.track);
                beginWindow(s, p);
                continue;
            }
            accumulate(s, p);
            if (++s.ticks < FRAME_SKIP) continue;
            JsonObject line = new JsonObject();
            line.add("obs", s.pending);
            line.add("act", action(s, p));
            if (!write(s, line)) {
                it.remove();
                continue;
            }
            s.steps++;
            s.pending = Observer.observe(p, s.track);
            beginWindow(s, p);
            if (s.steps % 5 == 0) {
                int secs = (server.getTickCount() - s.startTick) / 20;
                p.sendSystemMessage(Component.literal(String.format(Locale.ROOT, "● REC %s · %d:%02d · %d steps",
                        s.task, secs / 60, secs % 60, s.steps)), true);
            }
        }
    }

    private void finish(MinecraftServer server, ServerPlayer p, Session s, String why) {
        endLine(s, p, why);
        close(s);
        sessions.remove(p.getUUID());
        tell(p, "Recording saved · " + s.steps + " steps · " + s.path.getFileName());
    }

    /** The last line: the observation after the final action, so its reward can be worked out. */
    private void endLine(Session s, ServerPlayer p, String why) {
        JsonObject line = new JsonObject();
        if (p != null) line.add("obs", Observer.observe(p, s.track));
        line.addProperty("end", why);
        write(s, line);
    }

    private static void beginWindow(Session s, ServerPlayer p) {
        s.ticks = s.forward = s.strafe = 0;
        s.jump = s.sneak = s.sprint = s.destroying = s.using = s.usedItem = s.opened = false;
        s.yaw = p.getYRot();
        s.pitch = p.getXRot();
        s.slot = p.getInventory().getSelectedSlot();
        s.hurtMobAt = p.getLastHurtMobTimestamp();
        remember(s, p);
    }

    private static void remember(Session s, ServerPlayer p) {
        ItemStack main = p.getMainHandItem(), off = p.getOffhandItem();
        s.mainItem = main.getItem();
        s.mainCount = main.getCount();
        s.offItem = off.getItem();
        s.offCount = off.getCount();
        s.lastSlot = p.getInventory().getSelectedSlot();
        s.menuOpen = p.containerMenu != p.inventoryMenu;
    }

    private static void accumulate(Session s, ServerPlayer p) {
        Input in = p.getLastClientInput();
        s.forward += (in.forward() ? 1 : 0) - (in.backward() ? 1 : 0);
        s.strafe += (in.left() ? 1 : 0) - (in.right() ? 1 : 0);
        s.jump |= in.jump();
        s.sneak |= in.shift();
        s.sprint |= in.sprint() || p.isSprinting();
        s.destroying |= Observer.isDestroying(p);
        s.using |= p.isUsingItem();
        // An item used up without holding use (a torch or block placed): a click of use.
        if (!p.isUsingItem() && p.getInventory().getSelectedSlot() == s.lastSlot) {
            ItemStack main = p.getMainHandItem(), off = p.getOffhandItem();
            if (s.mainCount > 0 && (main.isEmpty() || main.getItem() == s.mainItem) && main.getCount() < s.mainCount) s.usedItem = true;
            if (s.offCount > 0 && (off.isEmpty() || off.getItem() == s.offItem) && off.getCount() < s.offCount) s.usedItem = true;
        }
        if (!s.menuOpen && p.containerMenu != p.inventoryMenu) s.opened = true;
        remember(s, p);
    }

    private static JsonObject action(Session s, ServerPlayer p) {
        JsonObject a = new JsonObject();
        int half = FRAME_SKIP / 2;
        a.addProperty("forward", s.forward >= half ? 1 : s.forward <= -half ? -1 : 0);
        a.addProperty("strafe", s.strafe >= half ? 1 : s.strafe <= -half ? -1 : 0);
        a.addProperty("jump", s.jump);
        a.addProperty("sneak", s.sneak);
        a.addProperty("sprint", s.sprint);
        a.addProperty("yaw", Math.round(Mth.wrapDegrees(p.getYRot() - s.yaw) * 100) / 100.0);
        a.addProperty("pitch", Math.round((p.getXRot() - s.pitch) * 100) / 100.0);
        boolean hitMob = p.getLastHurtMobTimestamp() != s.hurtMobAt;
        a.addProperty("attack", s.destroying ? 2 : hitMob ? 1 : 0);
        a.addProperty("use", s.using ? 2 : s.usedItem ? 1 : 0);
        int slot = p.getInventory().getSelectedSlot();
        a.addProperty("hotbar", slot != s.slot ? slot + 1 : 0);
        a.addProperty("special", s.opened ? 1 : 0);
        return a;
    }

    private static boolean write(Session s, JsonObject line) {
        try {
            s.out.write(line.toString());
            s.out.write('\n');
            return true;
        } catch (IOException e) {
            Gym.LOG.warn("Recording to {} failed: {}", s.path, e.toString());
            close(s);
            return false;
        }
    }

    private static void close(Session s) {
        try {
            if (s.out != null) s.out.close();
        } catch (IOException ignored) {
        }
        s.out = null;
    }

    void closeAll() {
        sessions.values().forEach(s -> {
            endLine(s, null, "server_stop");
            close(s);
        });
        sessions.clear();
    }

    private static void tell(ServerPlayer p, String msg) {
        p.sendSystemMessage(Component.literal("[mc-ai] " + msg));
    }
}
