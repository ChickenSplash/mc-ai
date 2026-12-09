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
import java.util.Map;
import java.util.UUID;
import java.util.function.Predicate;
import java.util.zip.GZIPOutputStream;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.player.Input;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;

/**
 * Records every real player, all the time, as demonstrations: every {@link #FRAME_SKIP} ticks the
 * snapshot (exactly as a bot gets it) and what the player did over the next {@link #FRAME_SKIP}
 * ticks, in the bot's action format, one JSON line each.
 *
 * <p>Files: {@code <data>/<server>/<player>/<yyyyMMdd-HHmmss>.jsonl.gz}, a new one each
 * session and each hour. First line {@code {"meta":...}} names the feature table; then
 * {@code {"obs":...,"act":...}} lines; {@code {"gap":"dead"}} marks time spent dead; the last line
 * is {@code {"obs":...,"end":why}}.
 *
 * <p>A snapshot that fails (a game change the observer doesn't know yet) never reaches the game:
 * that player's file is closed with {@code {"end":"error"}} and they aren't recorded again for
 * {@link #RETRY_TICKS}. If failures keep coming, {@link McAi} switches recording off.
 */
final class Recorder {
    static final int FRAME_SKIP = 4;
    static final long FILE_TICKS = 20L * 60 * 60;
    static final int RETRY_TICKS = 20 * 60;
    /** After this many failed snapshots in one run, the failure is passed up and recording stops. */
    static final int MAX_FAILURES = 20;

    private final Path dir;
    private final String server;
    private final String table;
    private final Map<UUID, Observer.Track> tracks;
    private final Map<UUID, Session> sessions = new HashMap<>();
    /** Players not to record again before this tick, after a failure. */
    private final Map<UUID, Integer> retryAt = new HashMap<>();
    private int failures;

    Recorder(Path dataDir, String server, String table, Map<UUID, Observer.Track> tracks) {
        this.dir = dataDir.resolve(server);
        this.server = server;
        this.table = table;
        this.tracks = tracks;
    }

    private static final class Session {
        Path path;
        Writer out;
        Observer.Track track;
        JsonObject pending;
        long steps, startTick;
        boolean dead;
        // The current window.
        int ticks, forward, strafe;
        boolean jump, sneak, sprint, destroying, using, usedItem, opened, usedEntity;
        int clickSlot, click, drop, special, button;
        float yaw, pitch;
        int slot, hurtMobAt;
        // Last tick, for spotting items used up and menus opened.
        Item mainItem, offItem;
        int mainCount, offCount, lastSlot;
        boolean menuOpen;
    }

    /** Call every tick; {@code isBot} tells the bots apart, which are never recorded. */
    void tick(MinecraftServer srv, Predicate<ServerPlayer> isBot) {
        int now = srv.getTickCount();
        retryAt.values().removeIf(t -> t <= now);
        for (ServerPlayer p : srv.getPlayerList().getPlayers())
            if (!sessions.containsKey(p.getUUID()) && !retryAt.containsKey(p.getUUID()) && !isBot.test(p)) start(srv, p);
        Iterator<Map.Entry<UUID, Session>> it = sessions.entrySet().iterator();
        while (it.hasNext()) {
            Map.Entry<UUID, Session> e = it.next();
            Session s = e.getValue();
            ServerPlayer p = srv.getPlayerList().getPlayer(e.getKey());
            if (p == null) {
                endLine(s, null, "left");
                close(s);
                it.remove();
                continue;
            }
            try {
                if (!step(srv, s, p)) it.remove();
            } catch (RuntimeException ex) {
                McAi.LOG.error("Recording {} failed; not recording them for a minute", p.getGameProfile().name(), ex);
                JsonObject line = new JsonObject();
                line.addProperty("end", "error");
                write(s, line);
                close(s);
                it.remove();
                retryAt.put(e.getKey(), now + RETRY_TICKS);
                if (++failures >= MAX_FAILURES) throw new IllegalStateException(failures + " failed snapshots", ex);
            }
        }
    }

    /** One tick of one player's session; false when the session is over. */
    private boolean step(MinecraftServer srv, Session s, ServerPlayer p) {
        s.track.tick(p);
        if (!p.isAlive()) {
            if (!s.dead) write(s, gap("dead"));
            s.dead = true;
            s.pending = null;
            return true;
        }
        s.dead = false;
        if (s.pending == null) {
            begin(s, p);
            return true;
        }
        accumulate(s, p);
        if (++s.ticks < FRAME_SKIP) return true;
        if (!flush(s, p)) return false;
        if (srv.getTickCount() - s.startTick >= FILE_TICKS) {
            endLine(s, p, "hour");
            close(s);
            return false;  // a fresh file starts next tick
        }
        begin(s, p);
        return true;
    }

    /** The player right-clicked a mob or vehicle. */
    void usedEntity(ServerPlayer p) {
        Session s = sessions.get(p.getUUID());
        if (s != null && s.pending != null) s.usedEntity = true;
    }

    private void start(MinecraftServer srv, ServerPlayer p) {
        Session s = new Session();
        String name = p.getGameProfile().name();
        String stamp = LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyyMMdd-HHmmss"));
        s.path = dir.resolve(name).resolve(stamp + ".jsonl.gz");
        try {
            Files.createDirectories(s.path.getParent());
            s.out = new OutputStreamWriter(new GZIPOutputStream(Files.newOutputStream(s.path)), StandardCharsets.UTF_8);
        } catch (IOException e) {
            McAi.LOG.warn("Cannot record {}: {}", name, e.toString());
            return;
        }
        s.track = tracks.computeIfAbsent(p.getUUID(), k -> new Observer.Track());
        s.track.reset();
        s.startTick = srv.getTickCount();
        JsonObject meta = new JsonObject();
        meta.addProperty("player", name);
        meta.addProperty("server", server);
        meta.addProperty("table", table);
        meta.addProperty("frame_skip", FRAME_SKIP);
        meta.addProperty("obs_version", Observer.VERSION);
        meta.addProperty("started", LocalDateTime.now().toString());
        JsonObject line = new JsonObject();
        line.add("meta", meta);
        if (write(s, line)) sessions.put(p.getUUID(), s);
    }

    /**
     * A click, drop or special from a packet, just before the server acts on it. A step holds at
     * most one of each kind: a second one in the same step (fast clicking) ends the step early, and
     * a new step starts with a snapshot taken now, so every recorded click follows the snapshot it
     * was made from.
     */
    void input(ServerPlayer p, int kind, int a, int b) {
        Session s = sessions.get(p.getUUID());
        if (s == null || s.pending == null) return;
        boolean taken = switch (kind) {
            case Inputs.CLICK -> s.clickSlot != 0;
            case Inputs.DROP -> s.drop != 0;
            case Inputs.BUTTON -> s.button != 0;
            default -> s.special != 0;
        };
        if (taken) {
            if (!flush(s, p)) return;
            begin(s, p);
        }
        switch (kind) {
            case Inputs.CLICK -> {
                s.clickSlot = a;
                s.click = b;
            }
            case Inputs.DROP -> s.drop = a;
            case Inputs.BUTTON -> s.button = a >= 0 && a < Inputs.BUTTONS ? a + 1 : 0;
            default -> s.special = a;
        }
    }

    /** Writes the current step: its snapshot and what the player did since. */
    private static boolean flush(Session s, ServerPlayer p) {
        JsonObject line = new JsonObject();
        line.add("obs", s.pending);
        line.add("act", action(s, p));
        if (!write(s, line)) return false;
        s.steps++;
        return true;
    }

    private static JsonObject gap(String why) {
        JsonObject o = new JsonObject();
        o.addProperty("gap", why);
        return o;
    }

    /** The last line: the snapshot after the final action, so its reward can be worked out. */
    private static void endLine(Session s, ServerPlayer p, String why) {
        JsonObject line = new JsonObject();
        if (p != null && p.isAlive()) line.add("obs", Observer.observe(p, s.track));
        line.addProperty("end", why);
        write(s, line);
    }

    private static void begin(Session s, ServerPlayer p) {
        s.pending = Observer.observe(p, s.track);
        s.ticks = s.forward = s.strafe = 0;
        s.jump = s.sneak = s.sprint = s.destroying = s.using = s.usedItem = s.opened = s.usedEntity = false;
        s.clickSlot = s.click = s.drop = s.special = s.button = 0;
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
        // Opening a chest, crafting table or similar is a click of use.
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
        a.addProperty("use", s.using ? 2 : s.usedItem || s.opened || s.usedEntity ? 1 : 0);
        int slot = p.getInventory().getSelectedSlot();
        a.addProperty("hotbar", slot != s.slot ? slot + 1 : 0);
        a.addProperty("slot", s.clickSlot);
        a.addProperty("click", s.click);
        a.addProperty("drop", s.drop);
        a.addProperty("special", s.special);
        a.addProperty("button", s.button);
        return a;
    }

    private static boolean write(Session s, JsonObject line) {
        if (s.out == null) return false;
        try {
            s.out.write(line.toString());
            s.out.write('\n');
            return true;
        } catch (IOException e) {
            McAi.LOG.warn("Recording to {} failed: {}", s.path, e.toString());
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

    /** Ends every file. Never throws: the server is stopping and must still save the world. */
    void closeAll(MinecraftServer srv) {
        sessions.forEach((id, s) -> {
            try {
                endLine(s, srv.getPlayerList().getPlayer(id), "server_stop");
            } catch (RuntimeException e) {
                McAi.LOG.warn("Ending a recording failed", e);
                JsonObject line = new JsonObject();
                line.addProperty("end", "server_stop");
                write(s, line);
            }
            close(s);
        });
        sessions.clear();
    }
}
