"""Behaviour cloning: teach the network to copy recorded human play before reinforcement learning.

    uv run bc.py [--task mine] [--updates 3000]

Reads every recording in demos/<task>/ (made in game with `!rec mine`), trains the same network
train.py uses to predict what you did at each step, and also to predict how much reward followed
(so RL starts with a sensible value estimate). Saves models/agent/bc.zip; start RL from it with
`uv run train.py --init ../models/agent/bc.zip`.

The accuracies it prints are per action part on held-out recordings: how often its most likely
choice matches yours. Movement and attack should get high; turning is noisy by nature.
"""

import argparse
import gzip
import json
import random
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from stable_baselines3.common.vec_env import DummyVecEnv

import spec
from model import make_model
from tasks import TASK_CLASSES

ROOT = Path(__file__).resolve().parent.parent
GAMMA = 0.995
DEATH_BLANK = 10  # steps before a death not to copy: the mistake that killed you
RARE_BOOST = 5    # how much more often windows with lava in view or getting hurt are practised


class SpacesEnv(gym.Env):
    """Only the spaces, to build a model without a server."""

    def __init__(self):
        self.observation_space = spec.observation_space()
        self.action_space = spec.action_space()


def load_episode(path, task):
    lines = [json.loads(l) for l in gzip.open(path, "rt", encoding="utf-8") if l.strip()]
    meta = lines[0].get("meta", {})
    steps = [l for l in lines[1:] if "act" in l]
    end = lines[-1] if "end" in lines[-1] else {}
    if len(steps) < 8:
        return None
    raws = [s["obs"] for s in steps] + [end.get("obs")]
    acts = np.stack([spec.from_mod(s["act"]) for s in steps])
    obs, prev = [], spec.NOOP
    for raw, a in zip(raws[:-1], acts):
        obs.append(spec.encode(raw, meta.get("task", task.name), None, prev))
        prev = a
    rewards = np.array([task.reward(raws[i], raws[i + 1]) if raws[i + 1] else 0.0 for i in range(len(steps))], np.float32)
    returns = np.zeros_like(rewards)
    g = 0.0
    for i in reversed(range(len(rewards))):
        g = rewards[i] + GAMMA * g
        returns[i] = g
    weight = np.ones(len(steps), np.float32)
    if end.get("end") == "death":
        weight[-DEATH_BLANK:] = 0
    stacked = {k: np.stack([o[k] for o in obs]) for k in obs[0]}
    rare = (stacked["blocks"] == spec.B_LAVA).any(axis=(1, 2, 3)) | np.array([bool(r["ev"]["hurt"]) for r in raws[:-1]])
    return {
        "obs": stacked, "act": acts, "ret": returns, "w": weight, "name": path.name,
        "reward": float(rewards.sum()), "pick": np.where(rare, RARE_BOOST, 1.0), "rare": int(rare.sum()),
    }


def batch(episodes, n_seq, seq_len, rng, device):
    """n_seq random windows of seq_len steps, laid out sequence after sequence (as the LSTM wants)."""
    # Pick steps (rare ones RARE_BOOST times as often), then a window that contains the step.
    totals = np.array([e["pick"].sum() for e in episodes])
    picks = rng.choice(len(episodes), n_seq, p=totals / totals.sum())
    obs = {k: [] for k in episodes[0]["obs"]}
    act, ret, w, starts = [], [], [], []
    for i in picks:
        e = episodes[i]
        n = len(e["act"])
        at = int(rng.choice(n, p=e["pick"] / e["pick"].sum()))
        s = int(np.clip(at - rng.integers(0, seq_len), 0, max(0, n - seq_len)))
        idx = np.arange(s, s + seq_len).clip(max=n - 1)
        valid = (np.arange(s, s + seq_len) < n).astype(np.float32)
        for k in obs:
            obs[k].append(e["obs"][k][idx])
        act.append(e["act"][idx])
        ret.append(e["ret"][idx])
        w.append(e["w"][idx] * valid)
        st = np.zeros(seq_len, np.float32)
        st[0] = 1
        starts.append(st)
    t = lambda a: torch.as_tensor(np.concatenate(a), device=device)
    return {k: t(v) for k, v in obs.items()}, t(act), t(ret), t(w), t(starts)


def run(policy, obs, act, ret, w, starts, n_seq):
    shape = (policy.lstm_actor.num_layers, n_seq, policy.lstm_actor.hidden_size)
    zeros = lambda: torch.zeros(shape, device=act.device)
    states = RNNStates((zeros(), zeros()), (zeros(), zeros()))
    values, logp, entropy = policy.evaluate_actions(obs, act, states, starts)
    wsum = w.sum().clamp(min=1)
    pi_loss = -(logp * w).sum() / wsum
    v_loss = ((values.flatten() - ret) ** 2 * w).sum() / wsum
    return pi_loss, v_loss, entropy.mean()


@torch.no_grad()
def accuracy(policy, obs, act, w, starts, n_seq):
    shape = (policy.lstm_actor.num_layers, n_seq, policy.lstm_actor.hidden_size)
    h = torch.zeros(shape, device=act.device)
    features = policy.extract_features(obs)
    if isinstance(features, tuple):
        features = features[0]
    latent, _ = policy._process_sequence(features, (h, h.clone()), starts, policy.lstm_actor)
    dist = policy._get_action_dist_from_latent(policy.mlp_extractor.forward_actor(latent))
    pred = torch.stack([d.probs.argmax(-1) for d in dist.distribution], dim=1)
    hit = (pred == act).float() * w[:, None]
    return (hit.sum(0) / w.sum().clamp(min=1)).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="mine")
    ap.add_argument("--updates", type=int, default=3000)
    ap.add_argument("--seqs", type=int, default=16, help="sequences per batch")
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--demos", type=Path, default=ROOT / "demos", help="folder holding <task>/*.jsonl.gz")
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "agent" / "bc.zip")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.set_num_threads(4)

    task = TASK_CLASSES[args.task]()
    files = sorted((args.demos / args.task).glob("*.jsonl.gz"))
    episodes = [e for e in (load_episode(f, task) for f in files) if e]
    if not episodes:
        raise SystemExit(f"no recordings in {args.demos / args.task}: record some in game with `!rec {args.task}`")
    total = sum(len(e["act"]) for e in episodes)
    print(f"{len(episodes)} recordings, {total} steps ({total * spec.FRAME_SKIP / 20 / 60:.1f} min of play)")
    for e in episodes:
        print(f"  {e['name']}: {len(e['act'])} steps, reward {e['reward']:+.1f}, {e['rare']} with lava in view or hurt")

    rng = np.random.default_rng(0)
    # Hold out the last 10% of every recording: with few recordings, holding out whole ones wastes too much.
    train, val = [], []
    for e in episodes:
        cut = int(len(e["act"]) * 0.9)
        for part, sl in ((train, slice(0, cut)), (val, slice(cut, None))):
            part.append({**{k: v[sl] for k, v in e.items() if isinstance(v, np.ndarray)},
                         "obs": {k: v[sl] for k, v in e["obs"].items()}})
    val_batches = [batch(val, args.seqs, args.seq_len, rng, args.device) for _ in range(4)]

    model = make_model(DummyVecEnv([SpacesEnv]), device=args.device)
    policy = model.policy
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-4)
    start, best = time.time(), float("inf")
    for u in range(1, args.updates + 1):
        policy.train()
        obs, act, ret, w, starts = batch(train, args.seqs, args.seq_len, rng, args.device)
        pi_loss, v_loss, ent = run(policy, obs, act, ret, w, starts, args.seqs)
        loss = pi_loss + 0.05 * v_loss - 0.001 * ent
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        if u % 100 == 0 or u == args.updates:
            policy.eval()
            vpi, acc = 0.0, 0.0
            with torch.no_grad():
                for obs, act, ret, w, starts in val_batches:
                    vpi += run(policy, obs, act, ret, w, starts, args.seqs)[0].item() / len(val_batches)
                    acc += accuracy(policy, obs, act, w, starts, args.seqs) / len(val_batches)
            accs = " ".join(f"{n[:4]} {a:.0%}" for n, a in zip(spec.ACTION_NAMES, acc))
            mark = ""
            if vpi < best:
                best, mark = vpi, "  ← best so far, saved"
                args.out.parent.mkdir(parents=True, exist_ok=True)
                model.save(args.out)
            print(f"{u:5d}  train {pi_loss.item():.3f}  held-out {vpi:.3f}{mark}  {time.time() - start:.0f}s\n       {accs}")
    print(f"saved the best (held-out {best:.3f}) as {args.out}")


if __name__ == "__main__":
    main()
