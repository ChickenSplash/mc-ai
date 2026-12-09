package dev.chickensplash.mcai;

import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.entity.player.Inventory;
import net.minecraft.world.inventory.AbstractContainerMenu;
import net.minecraft.world.inventory.ContainerInput;
import net.minecraft.world.inventory.MerchantMenu;
import net.minecraft.world.inventory.Slot;

/**
 * Menu slots and clicks in the spec v2 action format, for both directions: a person's click
 * packets become actions (for recordings), and the bot's actions become clicks.
 *
 * <p>Action slots: 0 none, 1-54 the open menu's own slots (a chest's, a crafting grid's; with no
 * menu open, the 2x2 crafting grid and its result), 55-95 the player's 41 slots (main 0-35, armour
 * feet to head 36-39, off hand 40), 96 outside the window (drops what the cursor holds).
 *
 * <p>Click types: 0 left, 1 right, 2 shift, 3-11 swap with hotbar slot 1-9, 12 swap with off hand,
 * 13 throw one, 14 throw the stack.
 *
 * <p>Buttons: a menu's own choices, which aren't slots: a villager's trade N (picked from the list
 * on the left, which fills the payment slots), an enchanting table's option N, a stonecutter's
 * recipe N, a loom's pattern N. Action value N + 1, 0 none; up to {@link #BUTTONS}.
 */
public final class Inputs {
    static final int MENU_SLOTS = 54, OWN_SLOTS = 41, OUTSIDE = 1 + MENU_SLOTS + OWN_SLOTS;
    static final int CLICK_TYPES = 15;
    static final int BUTTONS = 32;

    /**
     * Input kinds passed to {@link #listener}: a click {slot, type}, a drop {1 one, 2 stack}, a
     * special {code}, a button {choice}.
     */
    public static final int CLICK = 0, DROP = 1, SPECIAL = 2, BUTTON = 3;
    public static final int SPECIAL_CLOSE = 1, SPECIAL_SWAP_HANDS = 2;

    /** Hears what a person does through packets, just before the server acts on it (the recorder). */
    interface Listener {
        void input(ServerPlayer p, int kind, int a, int b);
    }

    static Listener listener;

    private Inputs() {
    }

    /** Never throws: a recording problem must not get in the way of the game handling the packet. */
    public static void input(ServerPlayer p, int kind, int a, int b) {
        if (listener == null) return;
        try {
            listener.input(p, kind, a, b);
        } catch (RuntimeException e) {
            McAi.LOG.warn("Recording an input of {} failed", p.getGameProfile().name(), e);
        }
    }

    /** Presses the open menu's choice {@code n} for the bot, as the game does for a person's packet. */
    static void button(ServerPlayer p, int n) {
        AbstractContainerMenu menu = p.containerMenu;
        if (n < 0 || n >= BUTTONS || menu == p.inventoryMenu || !menu.stillValid(p)) return;
        if (menu instanceof MerchantMenu m) {
            if (n >= m.getOffers().size()) return;
            m.setSelectionHint(n);
            m.tryMoveItems(n);
        } else if (menu.clickMenuButton(p, n)) {
            menu.broadcastChanges();
        }
    }

    /** A click packet's (menu slot number, button, input) as {action slot, click type}, or null if it maps to none. */
    public static int[] fromPacket(ServerPlayer p, AbstractContainerMenu menu, int slotNum, int button, ContainerInput input) {
        int slot = slotNum == AbstractContainerMenu.SLOT_CLICKED_OUTSIDE ? OUTSIDE : toAction(p, menu, slotNum);
        if (slot <= 0) return null;
        int type = switch (input) {
            case PICKUP -> button == 1 ? 1 : 0;
            case PICKUP_ALL -> 0;                         // a double click: collects like a left click
            case QUICK_MOVE -> 2;
            case SWAP -> button == Inventory.SLOT_OFFHAND ? 12 : button >= 0 && button < 9 ? 3 + button : -1;
            case THROW -> button == 1 ? 14 : 13;
            // Dragging over slots: each slot added becomes a right click (one item each).
            case QUICK_CRAFT -> AbstractContainerMenu.getQuickcraftHeader(button) == 1 ? 1 : -1;
            case CLONE -> -1;
        };
        return type < 0 ? null : new int[]{slot, type};
    }

    /** Applies an action's click for the bot. */
    static void click(ServerPlayer p, int slot, int type) {
        AbstractContainerMenu menu = p.containerMenu;
        int slotNum = slot == OUTSIDE ? AbstractContainerMenu.SLOT_CLICKED_OUTSIDE : toMenu(p, menu, slot);
        if (slotNum == -1) return;
        if (slotNum == AbstractContainerMenu.SLOT_CLICKED_OUTSIDE && type > 1) return;
        switch (type) {
            case 0, 1 -> menu.clicked(slotNum, type, ContainerInput.PICKUP, p);
            case 2 -> menu.clicked(slotNum, 0, ContainerInput.QUICK_MOVE, p);
            case 12 -> menu.clicked(slotNum, Inventory.SLOT_OFFHAND, ContainerInput.SWAP, p);
            case 13, 14 -> menu.clicked(slotNum, type - 13, ContainerInput.THROW, p);
            default -> {
                if (type >= 3 && type <= 11) menu.clicked(slotNum, type - 3, ContainerInput.SWAP, p);
            }
        }
        menu.broadcastChanges();
    }

    static boolean own(ServerPlayer p, Slot s) {
        return s.container == p.getInventory();
    }

    /** Menu slot number -> action slot (0 if it has none). */
    static int toAction(ServerPlayer p, AbstractContainerMenu menu, int slotNum) {
        if (slotNum < 0 || slotNum >= menu.slots.size()) return 0;
        Slot s = menu.slots.get(slotNum);
        if (own(p, s)) return s.getContainerSlot() < OWN_SLOTS ? 1 + MENU_SLOTS + s.getContainerSlot() : 0;
        int k = 0;
        for (int i = 0; i < slotNum; i++) if (!own(p, menu.slots.get(i))) k++;
        return k < MENU_SLOTS ? 1 + k : 0;
    }

    /** Action slot -> menu slot number (-1 if this menu has no such slot). */
    static int toMenu(ServerPlayer p, AbstractContainerMenu menu, int slot) {
        int k = 0;
        for (int i = 0; i < menu.slots.size(); i++) {
            Slot s = menu.slots.get(i);
            if (own(p, s)) {
                if (slot == 1 + MENU_SLOTS + s.getContainerSlot()) return i;
            } else if (slot == 1 + k++) {
                return i;
            }
        }
        return -1;
    }
}
