package dev.chickensplash.mcai.mixin;

import dev.chickensplash.mcai.McAi;
import net.minecraft.advancements.triggers.CriteriaTriggers;
import net.minecraft.advancements.triggers.ItemUsedOnLocationTrigger;
import net.minecraft.core.BlockPos;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.item.ItemInstance;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Block placements, through the "placed a block" advancement trigger: the game fires it after
 * every block a player places (block items, buckets, flint and steel), with the position.
 */
@Mixin(ItemUsedOnLocationTrigger.class)
abstract class PlacedBlockMixin {
    @Inject(method = "trigger", at = @At("HEAD"))
    private void mcai$placed(ServerPlayer player, BlockPos pos, ItemInstance item, CallbackInfo ci) {
        if ((Object) this == CriteriaTriggers.PLACED_BLOCK) McAi.placed(player, pos);
    }
}
