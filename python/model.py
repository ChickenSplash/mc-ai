"""The network: a feature extractor for spec.py's observation, under RecurrentPPO's LSTM policy.

    observation ─┬─ blocks (rows) + light ── 3D convolutions ─────────┐
                 ├─ 96 item stacks (rows) ─── shared MLP, pooled + own ┤
                 ├─ entities (rows) ───────── shared MLP, max + mean ──┤
                 ├─ villager trades (rows) ── shared MLP, max ─────────┤
                 ├─ effects, damage, where, menu, enchanting options,  │
                 │  vehicle, crosshair, tools ─────────────────────────┼─ linear 512 ─ LSTM 512 ─┬─ actions
                 ├─ task, instruction, goal, previous action ──────────┤                        └─ value
                 └─ self ─────────────────────────────── linear ───────┘

Ids are looked up in the feature table (spec.Table) of the server's game version: each table row
(facts plus name words) goes through a small shared encoder, so blocks or items the network has
never met still get a sensible vector. The table is not part of the saved model: call
`attach_table(model, table)` after making or loading one.
"""

import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn
from torch.nn import functional as F

import spec

ROW = 32    # size of an item or entity vector
CELL = 16   # size of a block vector (the grid is big: kept small)


def mlp(n_in, n_out):
    return nn.Sequential(nn.Linear(n_in, n_out), nn.ReLU())


class McExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=512):
        super().__init__(observation_space, features_dim)
        self.words = nn.EmbeddingBag(spec.WORD_VOCAB, 32, mode="mean", padding_idx=0)
        self.block_enc = mlp(spec.BLOCK_DIM + 32, CELL)
        self.item_enc = mlp(spec.ITEM_DIM + 32, ROW)
        self.ent_enc = mlp(spec.ENT_DIM + 32, ROW)
        self.effect_enc = mlp(spec.EFFECT_DIM + 32, 16)
        self.task_emb = nn.Embedding(spec.TASK_VOCAB, 16)

        self.conv = nn.Sequential(
            nn.Conv3d(CELL + 2, 32, 3, padding=1), nn.ReLU(),
            nn.Conv3d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv3d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_conv = self.conv(torch.zeros(1, CELL + 2, *spec.GRID)).shape[1]
        self.grid_fc = mlp(n_conv, 256)
        self.stack_mlp = nn.Sequential(mlp(ROW + spec.STACK_FEATS + 3, 64), mlp(64, 64))
        self.own_fc = mlp(spec.OWN_SLOTS * 64 + 64, 192)       # own slots keep their places
        self.ent_mlp = nn.Sequential(mlp(ROW * 3 + 32 + spec.ENT_FEATS, 64), mlp(64, 64))  # + profession words
        self.trade_mlp = nn.Sequential(mlp(ROW * 3 + spec.TRADE_FEATS, 64), mlp(64, 64))
        n_misc = (16 + 2 + len(spec.DAMAGE_FLAGS) + 32 + 32 + 4      # effects, damage, where, menu
                  + 3 * spec.ENCH_FEATS + 64 + ROW                   # enchanting options, trades, vehicle
                  + CELL + ROW + 8 + 9 * 3                           # crosshair, tools
                  + 16 + 32 + 4)                                     # task, instruction, goal
        self.misc_fc = mlp(n_misc, 128)
        self.self_fc = mlp(spec.SELF_DIM, 64)
        n_act = sum(spec.ACTION_NVEC)
        self.head = mlp(256 + 192 + 128 + 128 + 64 + n_act, features_dim)
        self.register_buffer("act_offsets", torch.tensor([0, *np.cumsum(spec.ACTION_NVEC)[:-1].tolist()]))
        self.n_act = n_act
        # Where each stack slot is: menu, own, cursor (one-hot), as the stack MLP's extra input.
        where = torch.zeros(spec.N_STACKS, 3)
        where[:spec.MENU_SLOTS, 0] = 1
        where[spec.MENU_SLOTS:spec.CURSOR, 1] = 1
        where[spec.CURSOR, 2] = 1
        self.register_buffer("stack_where", where)
        for name in ("t_blocks", "t_block_words", "t_items", "t_item_words", "t_ents", "t_ent_words",
                     "t_effects", "t_effect_words", "t_menu_words", "t_profession_words"):
            self.register_buffer(name, torch.zeros(0), persistent=False)

    def set_table(self, table):
        dev = self.act_offsets.device
        for name in ("blocks", "block_words", "items", "item_words", "ents", "ent_words",
                     "effects", "effect_words", "menu_words", "profession_words"):
            setattr(self, "t_" + name, torch.as_tensor(getattr(table, name), device=dev))

    def _rows(self, feats, words, enc):
        return enc(torch.cat([feats, self.words(words)], dim=-1))

    def forward(self, o):
        if self.t_blocks.numel() == 0:
            raise RuntimeError("no feature table: call model.attach_table first")
        b = o["blocks"].shape[0]
        blocks = self._rows(self.t_blocks, self.t_block_words, self.block_enc)
        items = self._rows(self.t_items, self.t_item_words, self.item_enc)
        ents = self._rows(self.t_ents, self.t_ent_words, self.ent_enc)
        effects = self._rows(self.t_effects, self.t_effect_words, self.effect_enc)
        clamp = lambda ids, table: ids.long().clamp(0, table.shape[0] - 1)

        cells = F.embedding(clamp(o["blocks"], blocks), blocks).permute(0, 4, 1, 2, 3)  # B, CELL, H, W, W
        grid = self.grid_fc(self.conv(torch.cat([cells, o["light"]], dim=1)))

        st = torch.cat([items[clamp(o["stack_ids"], items)], o["stacks"], self.stack_where.expand(b, -1, -1)], dim=-1)
        st = self.stack_mlp(st) * o["stacks"][..., :1]           # empty slots are zero
        own = st[:, spec.MENU_SLOTS:spec.CURSOR].reshape(b, -1)
        inv = self.own_fc(torch.cat([own, st[:, :spec.MENU_SLOTS].max(1).values + st[:, spec.CURSOR]], dim=-1))

        ids = o["ent_ids"]
        prof = self.words(self.t_profession_words[clamp(ids[..., 3], self.t_profession_words)].reshape(-1, spec.NAME_WORDS))
        ent = torch.cat([ents[clamp(ids[..., 0], ents)], items[clamp(ids[..., 1], items)],
                         items[clamp(ids[..., 2], items)], prof.reshape(b, spec.N_ENTS, -1), o["ent"]], dim=-1)
        present = o["ent"][..., :1]
        ent = self.ent_mlp(ent) * present
        ent = torch.cat([ent.max(1).values, ent.sum(1) / present.sum(1).clamp(min=1)], dim=-1)

        eff = effects[clamp(o["effect_ids"], effects)]
        eff_present = (o["effect_ids"] > 0).float().unsqueeze(-1)
        eff = torch.cat([(eff * eff_present).max(1).values, (o["effects"] * eff_present).sum(1)], dim=-1)
        menu = self.words(self.t_menu_words[clamp(o["menu"][:, 0], self.t_menu_words)])
        tid = o["trade_ids"]
        trades = torch.cat([items[clamp(tid[..., 0], items)], items[clamp(tid[..., 1], items)],
                            items[clamp(tid[..., 2], items)], o["trades"]], dim=-1)
        trades = (self.trade_mlp(trades) * o["trades"][..., :1]).max(1).values
        vehicle = ents[clamp(o["vehicle_id"][:, 0], ents)]
        t = o["target_ids"]
        misc = torch.cat([
            eff, o["dmg"], self.words(o["where"].long()), menu, o["menu"][:, 1:],
            o["enchants"].reshape(b, -1), trades, vehicle,
            blocks[clamp(t[:, 0], blocks)], ents[clamp(t[:, 1], ents)], o["target"], o["tools"].reshape(b, -1),
            self.task_emb(o["task"][:, 0].long()), self.words(o["instruction"].long()), o["goal"],
        ], dim=-1)
        prev = torch.zeros(b, self.n_act, device=grid.device)
        prev.scatter_(1, o["prev_action"].long() + self.act_offsets, 1.0)

        return self.head(torch.cat([grid, inv, ent, self.misc_fc(misc), self.self_fc(o["self"]), prev], dim=-1))


POLICY_KWARGS = dict(
    features_extractor_class=McExtractor,
    lstm_hidden_size=512,
    n_lstm_layers=1,
    net_arch=dict(pi=[256], vf=[256]),
)

PPO_KWARGS = dict(
    n_steps=128,        # per bot, per update (x 128 bots = 16384 steps an update)
    batch_size=1024,
    n_epochs=4,
    learning_rate=1e-4,
    gamma=0.995,        # long horizon: a tunnel pays off over minutes
    gae_lambda=0.95,
    clip_range=0.1,     # small steps, so a behaviour-cloned start isn't wrecked early on
    ent_coef=0.003,
    vf_coef=0.5,
    max_grad_norm=0.5,
)


def attach_table(model, table):
    """Give every feature extractor in the model the server's feature table."""
    for m in model.policy.modules():
        if isinstance(m, McExtractor):
            m.set_table(table)


def make_model(env, table, device="cuda", tensorboard_log=None):
    model = RecurrentPPO("MultiInputLstmPolicy", env, policy_kwargs=POLICY_KWARGS, device=device,
                         tensorboard_log=tensorboard_log, verbose=1, **PPO_KWARGS)
    attach_table(model, table)
    return model
