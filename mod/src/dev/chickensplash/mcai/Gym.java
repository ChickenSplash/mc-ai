package dev.chickensplash.mcai;

import carpet.fakes.ServerPlayerInterface;
import carpet.helpers.EntityPlayerActionPack;
import carpet.helpers.EntityPlayerActionPack.Action;
import carpet.helpers.EntityPlayerActionPack.ActionType;
import carpet.patches.EntityPlayerMPFake;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.UUID;
import net.fabricmc.api.DedicatedServerModInitializer;
import net.fabricmc.fabric.api.entity.event.v1.ServerLivingEntityEvents;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerLifecycleEvents;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerTickEvents;
import net.fabricmc.fabric.api.event.player.PlayerBlockBreakEvents;
import net.fabricmc.fabric.api.message.v1.ServerMessageEvents;
import net.minecraft.core.BlockPos;
import net.minecraft.network.chat.Component;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.Container;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.GameType;
import net.minecraft.world.level.Level;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.HitResult;
import net.minecraft.world.phys.Vec3;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * A Gymnasium-style bridge driving several bots on one server. One Python client connects over
 * TCP and sends one JSON object per line; every reply is one JSON object per line. Bots are
 * Carpet fake players called Bot1, Bot2 ... and are addressed by index (0 = Bot1).
 *
 * <ul>
 *   <li>{@code {"cmd":"config","bots":8,"frame_skip":4,"tick_rate":20}}: spawns the bots (and
 *       removes any beyond that number), replies {@code {"ok":true}} once all are in the world.
 *   <li>{@code {"cmd":"reset","bots":[0,3],"commands":[...],"scenario":{"type":"underground",
 *       "radius":900,"y":[-58,-40],"safe":2},"kit":"mine","after":["... {bot} ..."]}}: for each
 *       listed bot (all if left out): runs the commands, puts it at a fresh spot (or at
 *       {@code "spawn":[x,y,z,yaw,pitch]}), gives the kit, full health and food, then runs the
 *       {@code after} commands with {@code {bot}} replaced by its name. Replies
 *       {@code {"obs":[...]}} in the same order.
 *   <li>{@code {"cmd":"step","actions":[...one per bot],"display":[...]}}: applies the actions,
 *       lets {@code frame_skip} ticks run, replies {@code {"obs":[...one per bot],"chat":[...]}}.
 *   <li>{@code {"cmd":"command","commands":[...]}}: reply {@code {"ok":true}}.
 * </ul>
 *
 * <p>Action: {@code forward}, {@code strafe} (-1, 0, 1; +1 strafe is left), {@code jump},
 * {@code sneak}, {@code sprint} (booleans), {@code yaw}, {@code pitch} (degrees to turn),
 * {@code attack} and {@code use} (0 release, 1 click, 2 hold: hold attack to mine, hold use to
 * raise the shield or eat), {@code hotbar} (0 keep, 1-9 select), {@code special} (0 nothing, 1
 * put everything but tools, weapons, torches and food into the container in view).
 *
 * <p>A bot never really dies, as respawning would hold up every other bot for several ticks:
 * its death is cancelled, it stops acting and reports {@code "alive":false} until it is reset.
 *
 * <p>While a client is connected and the game is waiting for its next message, the server thread
 * is held at the end of the tick, so the whole world stands still until Python answers: the game
 * and the agent stay in lockstep however slow either side is. With nobody connected the server
 * runs as normal. Human recordings ({@link Recorder}) are separate and need no client.
 */
public final class Gym implements DedicatedServerModInitializer {
    static final Logger LOG = LoggerFactory.getLogger("mc-ai-gym");
    static final String BOT_PREFIX = "Bot";
    static final int READ_TIMEOUT_MS = 120_000;
    /** Wall-clock, as ticks can run thousands a second while the logins happen off-thread. */
    static final long SPAWN_TIMEOUT_NS = 20_000_000_000L;
    /** Fresh spots are picked within this many blocks of 0,0 (the pre-generated area). */
    static final int SPAWN_RADIUS = Integer.parseInt(System.getenv().getOrDefault("MC_AI_RADIUS", "900"));
    /** Real players see the action bar text of the nearest bot within this distance. */
    static final double DISPLAY_RANGE = 48;

    /** Per-bot state kept between steps. */
    private static final class Bot {
        final String name;
        boolean attackHeld, useHeld, dead;
        int episode;
        long step;
        String display = "";

        Bot(String name) {
            this.name = name;
        }
    }

    private volatile Socket incoming;
    private ServerSocket listener;
    private Socket client;
    private BufferedReader in;
    private BufferedWriter out;

    private int frameSkip = 1;
    private int remaining;
    private boolean awaitingObs;
    /** A config or reset waiting for bots to arrive in the world. */
    private JsonObject pending;
    private long spawnDeadline;
    private MinecraftServer server;
    /** Set when the agent changed the tick rate, which goes back to 20 when it leaves. */
    private boolean fastTicks;
    private final List<Bot> bots = new ArrayList<>();
    private final Map<String, Bot> botsByName = new HashMap<>();

    private final Map<UUID, Observer.Track> tracks = new HashMap<>();
    private final Recorder recorder = new Recorder(tracks);
    private final JsonArray chat = new JsonArray();

    @Override
    public void onInitializeServer() {
        int port = Integer.parseInt(System.getenv().getOrDefault("MC_AI_PORT", "5555"));
        Thread acceptor = new Thread(() -> accept(port), "mc-ai-gym accept");
        acceptor.setDaemon(true);
        acceptor.start();
        ServerTickEvents.END_SERVER_TICK.register(this::tick);
        PlayerBlockBreakEvents.AFTER.register((level, player, pos, state, be) -> {
            Observer.Track t = tracks.get(player.getUUID());
            if (t != null) t.broken.add(Vocab.block(state, level, pos));
        });
        ServerLivingEntityEvents.ALLOW_DEATH.register((entity, source, amount) -> {
            if (!(entity instanceof EntityPlayerMPFake p)) return true;
            Bot b = botsByName.get(p.getGameProfile().name());
            if (b == null) return true;
            if (!b.dead) {
                b.dead = true;
                ((ServerPlayerInterface) p).getActionPack().stopAll();
                b.attackHeld = b.useHeld = false;
            }
            p.setHealth(p.getMaxHealth());
            return false;
        });
        ServerMessageEvents.CHAT_MESSAGE.register((message, sender, params) -> {
            if (recorder.onChat(sender.level().getServer(), sender, message.signedContent())) return;
            if (client == null || sender instanceof EntityPlayerMPFake) return;
            if (chat.size() >= 32) chat.remove(0);
            JsonArray line = new JsonArray();
            line.add(sender.getGameProfile().name());
            line.add(message.signedContent());
            chat.add(line);
        });
        ServerLifecycleEvents.SERVER_STOPPING.register(server -> {
            recorder.closeAll();
            drop();
            try {
                if (listener != null) listener.close();
            } catch (IOException ignored) {
            }
        });
    }

    private void accept(int port) {
        try (ServerSocket s = new ServerSocket()) {
            listener = s;
            s.bind(new InetSocketAddress(port));
            LOG.info("Waiting for an agent on port {}", port);
            while (!s.isClosed()) {
                Socket c = s.accept();
                c.setTcpNoDelay(true);
                c.setSoTimeout(READ_TIMEOUT_MS);
                Socket old = incoming;
                incoming = c;
                if (old != null) old.close();
            }
        } catch (IOException e) {
            if (listener == null || !listener.isClosed()) LOG.error("Agent listener stopped", e);
        }
    }

    private void tick(MinecraftServer server) {
        this.server = server;
        recorder.tick(server);
        Socket fresh = incoming;
        if (fresh != null) {
            incoming = null;
            drop();
            try {
                client = fresh;
                in = new BufferedReader(new InputStreamReader(fresh.getInputStream(), StandardCharsets.UTF_8));
                out = new BufferedWriter(new OutputStreamWriter(fresh.getOutputStream(), StandardCharsets.UTF_8));
                chat.asList().clear();
                LOG.info("Agent connected from {}", fresh.getRemoteSocketAddress());
            } catch (IOException e) {
                LOG.warn("Agent connection failed", e);
                drop();
            }
        }
        if (client == null) return;
        for (Bot b : bots) {
            ServerPlayer p = player(server, b);
            if (p != null) track(p).tick(p);
        }
        try {
            if (pending != null) {
                if (!finishPending(server)) return;
            } else if (awaitingObs) {
                if (--remaining > 0) return;
                awaitingObs = false;
                JsonObject reply = new JsonObject();
                JsonArray obs = new JsonArray();
                for (Bot b : bots) obs.add(observe(server, b));
                reply.add("obs", obs);
                reply.add("chat", chat.deepCopy());
                chat.asList().clear();
                send(reply);
                showDisplay(server);
            }
            serve(server);
        } catch (IOException | RuntimeException e) {
            LOG.warn("Agent dropped: {}", e.toString());
            drop();
        }
    }

    private Observer.Track track(ServerPlayer p) {
        return tracks.computeIfAbsent(p.getUUID(), k -> new Observer.Track());
    }

    /** Reads messages until one lets the game move on (a step, or a config or reset that needs ticks). */
    private void serve(MinecraftServer server) throws IOException {
        while (true) {
            String line = in.readLine();
            if (line == null) throw new IOException("agent closed the connection");
            JsonObject msg = JsonParser.parseString(line).getAsJsonObject();
            String cmd = msg.has("cmd") ? msg.get("cmd").getAsString() : "";
            switch (cmd) {
                case "config" -> {
                    if (msg.has("frame_skip")) frameSkip = Math.max(1, msg.get("frame_skip").getAsInt());
                    if (msg.has("tick_rate")) {
                        float rate = msg.get("tick_rate").getAsFloat();
                        run(server, "tick rate " + rate);
                        fastTicks = rate != 20f;
                    }
                    if (msg.has("bots")) setBots(server, msg.get("bots").getAsInt());
                    pending = msg;
                    if (!finishPending(server)) return;
                }
                case "reset" -> {
                    pending = msg;
                    if (!finishPending(server)) return;
                }
                case "step" -> {
                    JsonArray actions = msg.getAsJsonArray("actions");
                    JsonArray display = msg.has("display") ? msg.getAsJsonArray("display") : null;
                    for (int i = 0; i < bots.size(); i++) {
                        Bot b = bots.get(i);
                        if (display != null && i < display.size()) b.display = display.get(i).getAsString();
                        if (actions != null && i < actions.size()) apply(server, b, actions.get(i).getAsJsonObject());
                        b.step++;
                    }
                    remaining = frameSkip;
                    awaitingObs = true;
                    return;
                }
                case "command" -> {
                    runAll(server, msg, "commands");
                    send(ok());
                }
                case "close" -> {
                    drop();
                    return;
                }
                default -> {
                    JsonObject err = new JsonObject();
                    err.addProperty("error", "unknown cmd: " + cmd);
                    send(err);
                }
            }
        }
    }

    private void setBots(MinecraftServer server, int n) {
        n = Math.max(1, Math.min(64, n));
        while (bots.size() > n) {
            Bot b = bots.remove(bots.size() - 1);
            botsByName.remove(b.name);
            ServerPlayer p = player(server, b);
            if (p instanceof EntityPlayerMPFake f) f.kill(Component.literal("no longer needed"));
        }
        while (bots.size() < n) {
            Bot b = new Bot(BOT_PREFIX + (bots.size() + 1));
            bots.add(b);
            botsByName.put(b.name, b);
        }
    }

    /**
     * Spawns any bot not in the world and returns false while waiting for them; once all are
     * there, finishes the pending config (reply ok) or reset (reply observations).
     */
    private boolean finishPending(MinecraftServer server) throws IOException {
        boolean missing = false;
        for (Bot b : bots) {
            if (player(server, b) != null) continue;
            missing = true;
            if (!EntityPlayerMPFake.isSpawningPlayer(b.name))
                // High in the sky at 0,0 so it is never born inside rock; reset moves it.
                EntityPlayerMPFake.createFake(b.name, server, new Vec3(0.5, 320, 0.5), 0, 0,
                        Level.OVERWORLD, GameType.SURVIVAL, false);
        }
        if (missing) {
            if (spawnDeadline == 0) spawnDeadline = System.nanoTime() + SPAWN_TIMEOUT_NS;
            if (System.nanoTime() > spawnDeadline) throw new IOException("the bots did not spawn");
            return false;
        }
        spawnDeadline = 0;
        JsonObject msg = pending;
        pending = null;
        if (!"reset".equals(msg.get("cmd").getAsString())) {
            send(ok());
            return true;
        }
        runAll(server, msg, "commands");
        List<Integer> which = new ArrayList<>();
        if (msg.has("bots")) for (JsonElement e : msg.getAsJsonArray("bots")) which.add(e.getAsInt());
        else for (int i = 0; i < bots.size(); i++) which.add(i);
        JsonArray obs = new JsonArray();
        for (int i : which) {
            Bot b = bots.get(i);
            reset(server, b, msg);
            obs.add(observe(server, b));
        }
        JsonObject reply = new JsonObject();
        reply.add("obs", obs);
        send(reply);
        return true;
    }

    private void reset(MinecraftServer server, Bot b, JsonObject r) {
        ServerPlayer bot = player(server, b);
        ((ServerPlayerInterface) bot).getActionPack().stopAll();
        b.attackHeld = b.useHeld = b.dead = false;
        ServerLevel level = bot.level();
        double[] spawn = {0.5, -60, 0.5, 0, 0};
        if (r.has("scenario")) {
            JsonObject sc = r.getAsJsonObject("scenario");
            int radius = sc.has("radius") ? sc.get("radius").getAsInt() : SPAWN_RADIUS;
            JsonArray ys = sc.has("y") ? sc.getAsJsonArray("y") : null;
            int yMin = ys != null ? ys.get(0).getAsInt() : -58, yMax = ys != null ? ys.get(ys.size() - 1).getAsInt() : -58;
            int safe = sc.has("safe") ? sc.get("safe").getAsInt() : 2;
            BlockPos at = Scenario.underground(level, level.getRandom(), radius, yMin, yMax, safe);
            spawn = new double[]{at.getX() + 0.5, at.getY(), at.getZ() + 0.5, level.getRandom().nextFloat() * 360f - 180f, 0};
        }
        if (r.has("spawn")) {
            JsonArray a = r.getAsJsonArray("spawn");
            for (int i = 0; i < Math.min(5, a.size()); i++) spawn[i] = a.get(i).getAsDouble();
        }
        run(server, String.format(Locale.ROOT, "tp %s %.3f %.3f %.3f %.2f %.2f",
                b.name, spawn[0], spawn[1], spawn[2], spawn[3], spawn[4]));
        bot = player(server, b);
        if (r.has("kit")) Scenario.kit(server, bot, r.get("kit").getAsString());
        bot.setDeltaMovement(Vec3.ZERO);
        Scenario.heal(bot);
        if (r.has("after"))
            for (JsonElement c : r.getAsJsonArray("after")) run(server, c.getAsString().replace("{bot}", b.name));
        track(bot).reset();
        b.episode++;
        b.step = 0;
    }

    private void apply(MinecraftServer server, Bot b, JsonObject a) {
        ServerPlayer bot = player(server, b);
        if (bot == null || b.dead) return;
        EntityPlayerActionPack pack = ((ServerPlayerInterface) bot).getActionPack();
        pack.setForward(num(a, "forward"));
        pack.setStrafing(num(a, "strafe"));
        pack.setSprinting(flag(a, "sprint"));
        pack.setSneaking(flag(a, "sneak"));
        float yaw = num(a, "yaw"), pitch = num(a, "pitch");
        if (yaw != 0 || pitch != 0) pack.turn(yaw, pitch);
        if (flag(a, "jump")) pack.start(ActionType.JUMP, Action.once());
        int hotbar = (int) num(a, "hotbar");
        if (hotbar >= 1 && hotbar <= 9) bot.getInventory().setSelectedSlot(hotbar - 1);
        b.attackHeld = button(pack, ActionType.ATTACK, (int) num(a, "attack"), b.attackHeld);
        b.useHeld = button(pack, ActionType.USE, (int) num(a, "use"), b.useHeld);
        if ((int) num(a, "special") == 1) deposit(bot);
    }

    /** 0 release, 1 click once, 2 hold (started once and kept going). Returns whether it is now held. */
    private static boolean button(EntityPlayerActionPack pack, ActionType type, int mode, boolean held) {
        if (mode == 2) {
            if (!held) pack.start(type, Action.continuous());
            return true;
        }
        if (held) pack.start(type, null);
        if (mode == 1) pack.start(type, Action.once());
        return false;
    }

    /** Moves everything but tools, weapons, armour, torches and food into the container in view. */
    private void deposit(ServerPlayer bot) {
        HitResult hit = bot.pick(Observer.REACH, 1f, false);
        if (!(hit instanceof BlockHitResult bh) || hit.getType() != HitResult.Type.BLOCK) return;
        if (!(bot.level().getBlockEntity(bh.getBlockPos()) instanceof Container box)) return;
        int moved = 0;
        for (int i = 0; i < 36; i++) {
            ItemStack st = bot.getInventory().getItem(i);
            int cat = Vocab.item(st);
            boolean keep = (cat >= Vocab.I_PICKAXE && cat <= Vocab.I_ARROW) || cat == Vocab.I_FOOD
                    || (cat >= Vocab.I_HELMET && cat <= Vocab.I_BOOTS) || cat == 62;
            if (st.isEmpty() || keep) continue;
            int before = st.getCount();
            for (int j = 0; j < box.getContainerSize() && !st.isEmpty(); j++) {
                ItemStack there = box.getItem(j);
                if (there.isEmpty()) {
                    box.setItem(j, st.copy());
                    st.setCount(0);
                } else if (ItemStack.isSameItemSameComponents(there, st)) {
                    int n = Math.min(st.getCount(), box.getMaxStackSize(there) - there.getCount());
                    if (n > 0) {
                        there.grow(n);
                        st.shrink(n);
                    }
                }
            }
            moved += before - st.getCount();
            bot.getInventory().setItem(i, st.isEmpty() ? ItemStack.EMPTY : st);
        }
        box.setChanged();
        track(bot).deposited += moved;
    }

    private JsonObject observe(MinecraftServer server, Bot b) {
        ServerPlayer p = player(server, b);
        JsonObject o;
        if (p == null || b.dead) {
            o = p == null ? new JsonObject() : Observer.observe(p, track(p));
            o.addProperty("v", 1);
            o.addProperty("alive", false);
        } else {
            o = Observer.observe(p, track(p));
        }
        o.addProperty("bot", b.name);
        o.addProperty("episode", b.episode);
        o.addProperty("step", b.step);
        return o;
    }

    /** Each real player sees the action bar text of the nearest bot. */
    private void showDisplay(MinecraftServer server) {
        if (bots.isEmpty() || bots.get(0).step % 5 != 0) return;
        for (ServerPlayer p : server.getPlayerList().getPlayers()) {
            if (p instanceof EntityPlayerMPFake) continue;
            Bot nearest = null;
            double best = DISPLAY_RANGE * DISPLAY_RANGE;
            for (Bot b : bots) {
                ServerPlayer bp = player(server, b);
                if (bp == null || bp.level() != p.level()) continue;
                double d = bp.distanceToSqr(p);
                if (d < best) {
                    best = d;
                    nearest = b;
                }
            }
            if (nearest == null) continue;
            String text = nearest.name + " · ep " + nearest.episode + " · step " + nearest.step
                    + (nearest.display.isEmpty() ? "" : " · " + nearest.display);
            p.sendSystemMessage(Component.literal(text), true);
        }
    }

    private static ServerPlayer player(MinecraftServer server, Bot b) {
        return server.getPlayerList().getPlayerByName(b.name);
    }

    private static void runAll(MinecraftServer server, JsonObject msg, String key) {
        if (!msg.has(key)) return;
        for (JsonElement c : msg.getAsJsonArray(key)) run(server, c.getAsString());
    }

    static void run(MinecraftServer server, String command) {
        server.getCommands().performPrefixedCommand(server.createCommandSourceStack().withSuppressedOutput(), command);
    }

    private void send(JsonObject o) throws IOException {
        out.write(o.toString());
        out.write('\n');
        out.flush();
    }

    private void drop() {
        if (client != null) LOG.info("Agent disconnected");
        try {
            if (client != null) client.close();
        } catch (IOException ignored) {
        }
        client = null;
        if (fastTicks && server != null) run(server, "tick rate 20");
        fastTicks = false;
        in = null;
        out = null;
        pending = null;
        awaitingObs = false;
        spawnDeadline = 0;
        if (server != null)
            for (Bot b : bots) {
                ServerPlayer p = player(server, b);
                if (p != null) ((ServerPlayerInterface) p).getActionPack().stopAll();
                b.attackHeld = b.useHeld = false;
            }
    }

    private static JsonObject ok() {
        JsonObject o = new JsonObject();
        o.addProperty("ok", true);
        return o;
    }

    private static float num(JsonObject a, String k) {
        return a.has(k) ? a.get(k).getAsFloat() : 0f;
    }

    private static boolean flag(JsonObject a, String k) {
        return a.has(k) && a.get(k).getAsBoolean();
    }
}
