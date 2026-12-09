package dev.chickensplash.mcai.mixin;

import dev.chickensplash.mcai.Inputs;
import net.minecraft.network.protocol.game.ServerboundContainerButtonClickPacket;
import net.minecraft.network.protocol.game.ServerboundContainerClickPacket;
import net.minecraft.network.protocol.game.ServerboundContainerClosePacket;
import net.minecraft.network.protocol.game.ServerboundPlayerActionPacket;
import net.minecraft.network.protocol.game.ServerboundSelectTradePacket;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.server.network.ServerGamePacketListenerImpl;
import net.minecraft.world.inventory.MerchantMenu;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Passes on what a person does through packets the server otherwise only acts on (menu clicks,
 * closing a menu, dropping items, swapping hands, picking a trade, pressing a menu's button) to the recorder, before the server acts on it. Each handler runs twice
 * (first on the network thread, which hands it to the server thread), so only the server-thread
 * call counts.
 */
@Mixin(ServerGamePacketListenerImpl.class)
abstract class PacketListenerMixin {
    @Shadow
    public ServerPlayer player;

    @Inject(method = "handleContainerClick", at = @At("HEAD"))
    private void mcai$click(ServerboundContainerClickPacket packet, CallbackInfo ci) {
        if (!player.level().getServer().isSameThread()) return;
        if (packet.containerId() != player.containerMenu.containerId) return;
        int[] a = Inputs.fromPacket(player, player.containerMenu, packet.slotNum(), packet.buttonNum(), packet.containerInput());
        if (a != null) Inputs.input(player, Inputs.CLICK, a[0], a[1]);
    }

    @Inject(method = "handleContainerClose", at = @At("HEAD"))
    private void mcai$close(ServerboundContainerClosePacket packet, CallbackInfo ci) {
        if (!player.level().getServer().isSameThread()) return;
        if (player.containerMenu != player.inventoryMenu) Inputs.input(player, Inputs.SPECIAL, Inputs.SPECIAL_CLOSE, 0);
    }

    @Inject(method = "handlePlayerAction", at = @At("HEAD"))
    private void mcai$action(ServerboundPlayerActionPacket packet, CallbackInfo ci) {
        if (!player.level().getServer().isSameThread()) return;
        switch (packet.getAction()) {
            case DROP_ITEM -> Inputs.input(player, Inputs.DROP, 1, 0);
            case DROP_ALL_ITEMS -> Inputs.input(player, Inputs.DROP, 2, 0);
            case SWAP_ITEM_WITH_OFFHAND -> Inputs.input(player, Inputs.SPECIAL, Inputs.SPECIAL_SWAP_HANDS, 0);
            default -> {
            }
        }
    }

    @Inject(method = "handleSelectTrade", at = @At("HEAD"))
    private void mcai$trade(ServerboundSelectTradePacket packet, CallbackInfo ci) {
        if (!player.level().getServer().isSameThread()) return;
        if (player.containerMenu instanceof MerchantMenu) Inputs.input(player, Inputs.BUTTON, packet.getItem(), 0);
    }

    @Inject(method = "handleContainerButtonClick", at = @At("HEAD"))
    private void mcai$button(ServerboundContainerButtonClickPacket packet, CallbackInfo ci) {
        if (!player.level().getServer().isSameThread()) return;
        if (packet.containerId() != player.containerMenu.containerId) return;
        Inputs.input(player, Inputs.BUTTON, packet.buttonId(), 0);
    }
}
