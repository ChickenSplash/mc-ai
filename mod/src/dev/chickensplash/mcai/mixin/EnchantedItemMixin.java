package dev.chickensplash.mcai.mixin;

import dev.chickensplash.mcai.McAi;
import net.minecraft.advancements.triggers.EnchantedItemTrigger;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.item.ItemStack;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * An enchanting table handing over its result, through the "enchanted an item" advancement
 * trigger, which the game fires with the enchanted item once the levels are paid.
 */
@Mixin(EnchantedItemTrigger.class)
abstract class EnchantedItemMixin {
    @Inject(method = "trigger", at = @At("HEAD"))
    private void mcai$enchanted(ServerPlayer player, ItemStack item, int levels, CallbackInfo ci) {
        McAi.enchanted(player, item, ItemStack.EMPTY, ItemStack.EMPTY);
    }
}
