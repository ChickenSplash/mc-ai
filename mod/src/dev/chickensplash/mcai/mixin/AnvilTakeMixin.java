package dev.chickensplash.mcai.mixin;

import dev.chickensplash.mcai.McAi;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.inventory.AbstractContainerMenu;
import net.minecraft.world.inventory.AnvilMenu;
import net.minecraft.world.item.ItemStack;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/** An anvil handing over its result: the result and both inputs, before the inputs are used up. */
@Mixin(AnvilMenu.class)
abstract class AnvilTakeMixin {
    @Inject(method = "onTake", at = @At("HEAD"))
    private void mcai$take(Player player, ItemStack result, CallbackInfo ci) {
        AbstractContainerMenu menu = (AbstractContainerMenu) (Object) this;
        if (player instanceof ServerPlayer sp)
            McAi.enchanted(sp, result, menu.getSlot(0).getItem(), menu.getSlot(1).getItem());
    }
}
