"""The network: a feature extractor for spec.py's observation, under RecurrentPPO's LSTM policy.

    observation ─┬─ blocks + light ── 3D convolutions ────────────┐
                 ├─ inventory (41 slots) ─────────── linear ──────┤
                 ├─ entities (16) ── shared MLP, max + mean pool ─┤
                 ├─ crosshair, task + goal, previous action ──────┼─ linear 512 ─ LSTM 512 ─┬─ actions
                 └─ self ─────────────────────────── linear ──────┘                        └─ value
Categories (blocks, items, entities, task) go through embeddings: learned vectors per category.
"""

import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

import spec


class McExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=512):
        super().__init__(observation_space, features_dim)
        self.block_emb = nn.Embedding(spec.BLOCK_VOCAB, 16)
        self.item_emb = nn.Embedding(spec.ITEM_VOCAB, 16)
        self.ent_emb = nn.Embedding(max(spec.ENTITY_VOCAB, spec.ITEM_VOCAB), 16)
        self.face_emb = nn.Embedding(spec.FACE_VOCAB, 4)
        self.task_emb = nn.Embedding(spec.TASK_VOCAB, 16)

        self.conv = nn.Sequential(
            nn.Conv3d(16 + 2, 32, 3, padding=1), nn.ReLU(),
            nn.Conv3d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv3d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_conv = self.conv(torch.zeros(1, 18, *spec.GRID)).shape[1]
        self.grid_fc = nn.Sequential(nn.Linear(n_conv, 256), nn.ReLU())
        self.inv_fc = nn.Sequential(nn.Linear(spec.N_SLOTS * (16 + 2), 128), nn.ReLU())
        self.ent_mlp = nn.Sequential(nn.Linear(16 + 16 + spec.ENT_FEATS, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.self_fc = nn.Sequential(nn.Linear(spec.SELF_DIM, 64), nn.ReLU())
        n_act = sum(spec.ACTION_NVEC)
        n_cat = 256 + 128 + 128 + (16 + 4 + 16 + 2) + (16 + 4) + n_act + 64
        self.head = nn.Sequential(nn.Linear(n_cat, features_dim), nn.ReLU())
        self.register_buffer("act_offsets", torch.tensor([0, *torch.tensor(spec.ACTION_NVEC).cumsum(0)[:-1].tolist()]))
        self.n_act = n_act

    def forward(self, o):
        b = o["blocks"].shape[0]
        blocks = self.block_emb(o["blocks"].long()).permute(0, 4, 1, 2, 3)  # B, 16, H, W, W
        grid = self.grid_fc(self.conv(torch.cat([blocks, o["light"]], dim=1)))

        inv = torch.cat([self.item_emb(o["inv_ids"].long()), o["inv"]], dim=-1)
        inv = self.inv_fc(inv.reshape(b, -1))

        ids = o["ent_ids"].long()
        ent = self.ent_mlp(torch.cat([self.ent_emb(ids[..., 0]), self.ent_emb(ids[..., 1]), o["ent"]], dim=-1))
        present = o["ent"][..., :1]
        n = present.sum(1).clamp(min=1)
        ent = ent * present  # features are >= 0 (ReLU), so empty slots at 0 never win the max
        ent = torch.cat([ent.max(1).values, ent.sum(1) / n], dim=-1)

        t = o["target_ids"].long()
        target = torch.cat([self.block_emb(t[:, 0]), self.face_emb(t[:, 1]), self.ent_emb(t[:, 2]), o["target"]], dim=-1)
        task = torch.cat([self.task_emb(o["task"][:, 0].long()), o["goal"]], dim=-1)
        prev = torch.zeros(b, self.n_act, device=grid.device)
        prev.scatter_(1, o["prev_action"].long() + self.act_offsets, 1.0)

        return self.head(torch.cat([grid, inv, ent, target, task, prev, self.self_fc(o["self"])], dim=-1))


POLICY_KWARGS = dict(
    features_extractor_class=McExtractor,
    lstm_hidden_size=512,
    n_lstm_layers=1,
    net_arch=dict(pi=[256], vf=[256]),
)

PPO_KWARGS = dict(
    n_steps=128,        # per bot, per update (x 64 bots = 8192 steps an update)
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


def make_model(env, device="cuda", tensorboard_log=None):
    return RecurrentPPO("MultiInputLstmPolicy", env, policy_kwargs=POLICY_KWARGS, device=device,
                        tensorboard_log=tensorboard_log, verbose=1, **PPO_KWARGS)
