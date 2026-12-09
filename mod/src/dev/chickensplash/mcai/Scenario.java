package dev.chickensplash.mcai;

import java.util.List;
import java.util.Map;
import net.minecraft.core.BlockPos;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.util.RandomSource;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;

/**
 * Starting situations shared by the bot's episodes and human recordings, so the demonstrations
 * and the training start alike.
 */
final class Scenario {
    /** Items given by name: each entry is "slot item [count]" for the /item command. */
    static final Map<String, List<String>> KITS = Map.of(
            "mine", List.of(
                    "hotbar.0 diamond_pickaxe",
                    "hotbar.1 iron_sword",
                    "hotbar.2 torch 64",
                    "hotbar.3 cooked_beef 32",
                    "hotbar.4 cobblestone 64",
                    "weapon.offhand shield"));

    private Scenario() {
    }

    /**
     * A random underground spot within {@code radius} of 0,0 with its feet at a y from yMin to
     * yMax. Carves a 1x2 pocket to stand in, puts a solid floor under it, and turns any liquid
     * within {@code safe} blocks into stone so the episode doesn't start in lava.
     */
    static BlockPos underground(ServerLevel level, RandomSource rng, int radius, int yMin, int yMax, int safe) {
        int x = rng.nextInt(2 * radius + 1) - radius;
        int z = rng.nextInt(2 * radius + 1) - radius;
        int y = yMin + rng.nextInt(Math.max(1, yMax - yMin + 1));
        level.getChunk(x >> 4, z >> 4);
        BlockPos feet = new BlockPos(x, y, z);
        BlockState fill = y < 0 ? Blocks.DEEPSLATE.defaultBlockState() : Blocks.STONE.defaultBlockState();
        for (BlockPos p : BlockPos.betweenClosed(feet.offset(-safe, -safe, -safe), feet.offset(safe, safe + 1, safe)))
            if (!level.getFluidState(p).isEmpty()) level.setBlockAndUpdate(p, fill);
        level.setBlockAndUpdate(feet, Blocks.AIR.defaultBlockState());
        level.setBlockAndUpdate(feet.above(), Blocks.AIR.defaultBlockState());
        BlockPos floor = feet.below();
        if (level.getBlockState(floor).getCollisionShape(level, floor).isEmpty() || level.getBlockState(floor).is(Blocks.BEDROCK))
            level.setBlockAndUpdate(floor, fill);
        return feet;
    }

    static void kit(MinecraftServer server, ServerPlayer p, String kit) {
        List<String> items = KITS.get(kit);
        if (items == null) return;
        String name = p.getGameProfile().name();
        McAi.run(server, "clear " + name);
        for (String it : items) {
            String[] parts = it.split(" ");
            McAi.run(server, "item replace entity " + name + " " + parts[0] + " with " + parts[1]
                    + (parts.length > 2 ? " " + parts[2] : ""));
        }
        p.getInventory().setSelectedSlot(0);
    }

    static void heal(ServerPlayer p) {
        p.setHealth(p.getMaxHealth());
        p.getFoodData().setFoodLevel(20);
        p.getFoodData().setSaturation(5f);
        p.clearFire();
        p.setAirSupply(p.getMaxAirSupply());
        p.resetFallDistance();
        p.removeAllEffects();
    }
}
