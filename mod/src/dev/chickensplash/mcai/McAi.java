package dev.chickensplash.mcai;

import java.io.IOException;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;
import java.util.UUID;
import net.fabricmc.api.DedicatedServerModInitializer;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerLifecycleEvents;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerTickEvents;
import net.fabricmc.fabric.api.event.player.PlayerBlockBreakEvents;
import net.fabricmc.fabric.api.event.player.UseEntityCallback;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.core.BlockPos;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.InteractionResult;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.block.Block;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * The mc-ai server mod. Set up by environment variables:
 * <ul>
 *   <li>{@code MC_AI_DATA} (default {@code /mc-ai}): where feature tables and recordings go.
 *   <li>{@code MC_AI_PORT}: if set (and Carpet is installed), a Python agent can drive bots
 *       through this port ({@link Bridge}). Training servers only.
 *   <li>{@code MC_AI_RECORD=true}: records every real player ({@link Recorder}), named by
 *       {@code MC_AI_SERVER} (default {@code server}).
 * </ul>
 * On start it writes the feature table ({@link Table}) for this game version.
 *
 * <p>Nothing here may stop the game: every hook catches its own failures, and the recorder
 * switches itself off for a player whose snapshot keeps failing ({@link Recorder}).
 */
public final class McAi implements DedicatedServerModInitializer {
    static final Logger LOG = LoggerFactory.getLogger("mc-ai");
    static final Path DATA = Path.of(env("MC_AI_DATA", "/mc-ai"));
    /** Fresh spots for bots are picked within this many blocks of 0,0 (the pre-generated area). */
    static final int SPAWN_RADIUS = Integer.parseInt(env("MC_AI_RADIUS", "900"));

    /** Event tracking for every observed player (bots and recorded players), by UUID. */
    private static final Map<UUID, Observer.Track> tracks = new HashMap<>();
    private Bridge bridge;
    private Recorder recorder;

    @Override
    public void onInitializeServer() {
        int port = Integer.parseInt(env("MC_AI_PORT", "0"));
        boolean record = Boolean.parseBoolean(env("MC_AI_RECORD", "false"));
        if (port > 0) {
            if (FabricLoader.getInstance().isModLoaded("carpet")) bridge = new Bridge(port, tracks);
            else LOG.error("MC_AI_PORT is set but Carpet is missing: no bots");
        }
        PlayerBlockBreakEvents.AFTER.register((level, player, pos, state, be) -> {
            Observer.Track t = tracks.get(player.getUUID());
            if (t != null) t.broke(pos, Block.getId(state));
        });
        // Right-clicking a mob or vehicle (mounting, shearing, milking, trading): a click of use.
        UseEntityCallback.EVENT.register((player, level, hand, entity, hit) -> {
            if (!level.isClientSide() && recorder != null && player instanceof ServerPlayer sp) {
                try {
                    recorder.usedEntity(sp);
                } catch (RuntimeException e) {
                    LOG.warn("Recording a mob click failed", e);
                }
            }
            return InteractionResult.PASS;
        });
        ServerLifecycleEvents.SERVER_STARTED.register(server -> {
            Table table;
            try {
                table = Table.build(DATA);
            } catch (IOException e) {
                throw new IllegalStateException("cannot write the feature table to " + DATA, e);
            }
            LOG.info("Feature table {}", table.path);
            if (bridge != null) bridge.setTable(table.hash);
            if (record) {
                recorder = new Recorder(DATA, env("MC_AI_SERVER", "server"), table.hash, tracks);
                Inputs.listener = recorder::input;
            }
        });
        ServerTickEvents.END_SERVER_TICK.register(server -> {
            if (recorder != null) {
                try {
                    recorder.tick(server, p -> bridge != null && bridge.isBot(p));
                } catch (RuntimeException e) {
                    LOG.error("Recording failed: recording is off until the server restarts", e);
                    Recorder r = recorder;
                    recorder = null;
                    Inputs.listener = null;
                    r.closeAll(server);
                }
            }
            if (bridge != null) bridge.tick(server);
        });
        ServerLifecycleEvents.SERVER_STOPPING.register(server -> {
            if (recorder != null) recorder.closeAll(server);
            if (bridge != null) bridge.stop();
        });
    }

    /** A player placed a block, or poured a fluid, or lit a fire (from {@code PlacedBlockMixin}). */
    public static void placed(ServerPlayer player, BlockPos pos) {
        try {
            Observer.Track t = tracks.get(player.getUUID());
            if (t != null) t.placed(pos, Block.getId(player.level().getBlockState(pos)));
        } catch (RuntimeException e) {
            LOG.warn("Recording a placed block failed", e);
        }
    }

    /**
     * An enchanting table or anvil handed over {@code result} (from {@code EnchantedItemMixin} and
     * {@code AnvilTakeMixin}); {@code left} and {@code right} are the anvil's inputs, empty for the table.
     */
    public static void enchanted(ServerPlayer player, ItemStack result, ItemStack left, ItemStack right) {
        try {
            Observer.Track t = tracks.get(player.getUUID());
            if (t != null) t.enchanted(result, left, right);
        } catch (RuntimeException e) {
            LOG.warn("Recording an enchantment failed", e);
        }
    }

    static void run(MinecraftServer server, String command) {
        server.getCommands().performPrefixedCommand(server.createCommandSourceStack().withSuppressedOutput(), command);
    }

    private static String env(String key, String fallback) {
        String v = System.getenv(key);
        return v == null || v.isBlank() ? fallback : v;
    }
}
