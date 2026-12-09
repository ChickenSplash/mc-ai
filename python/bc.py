"""Behaviour cloning: teach the network to copy recorded play before reinforcement learning.

    uv run bc.py [--player ChickenSplash] [--server creative] [--updates 3000]

Reads the recordings in recordings/<server>/<player>/*.jsonl.gz (the mod records every real
player on servers with MC_AI_RECORD=true) and trains the same network train.py uses to predict
what the player did at each step. Saves models/agent/bc.zip; start RL from it with
`uv run train.py --init ../models/agent/bc.zip`.

The accuracies it prints are per action part on held-out play (the last 10% of every recording):
how often its most likely choice matches the player's. Turning is noisy by nature.
"""

import argparse
import gzip
import json
import time
import zlib
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from stable_baselines3.common.vec_env import DummyVecEnv

import spec
from model import make_model

ROOT = Path(__file__).resolve().parent.parent
RECORDINGS = ROOT / "recordings"
DEATH_BLANK = 10  # steps before a death not to copy: the mistake that killed the player
PLAYABLE_MODES = {"survival", "adventure"}


class SpacesEnv(gym.Env):
    """Only the spaces, to build a model without a server."""

    def __init__(self):
        self.observation_space = spec.observation_space()
        self.action_space = spec.action_space()


def read_lines(path):
    """A recording's JSON lines. A file the server never closed (it crashed or was killed) has no
    gzip end marker and may stop mid-line: read it up to there and drop the unfinished line."""
    lines = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        try:
            for line in f:
                if line.endswith("\n"):
                    lines.append(json.loads(line))
        except (EOFError, gzip.BadGzipFile, zlib.error):
            print(f"  {path.name}: cut off (the server stopped without closing it); using {len(lines)} lines")
    return lines


def load_recording(path):
    """A recording as (table hash, [segments]); a segment is unbroken survival play (split at
    deaths and at time spent in creative or spectator mode)."""
    lines = read_lines(path)
    meta = lines[0].get("meta", {})
    segments, steps = [], []

    def close(died):
        if len(steps) >= 8:
            acts = np.stack([spec.from_mod(s["act"]) for s in steps])
            obs, prev = [], spec.NOOP
            for s, a in zip(steps, acts):
                obs.append(spec.encode(s["obs"], "play", None, prev))
                prev = a
            w = np.ones(len(steps), np.float32)
            if died:
                w[-DEATH_BLANK:] = 0
            segments.append({"obs": {k: np.stack([o[k] for o in obs]) for k in obs[0]}, "act": acts, "w": w})
        steps.clear()

    for line in lines[1:]:
        if "act" in line:
            if line["obs"].get("alive") and line["obs"]["s"]["mode"] not in PLAYABLE_MODES:
                close(died=False)  # creative flying and the creative menu: nothing a bot can do
            else:
                steps.append(line)
        elif "gap" in line:
            close(died=line["gap"] == "dead")
    close(died=False)
    return meta.get("table"), segments


def batch(segments, n_seq, seq_len, rng, device):
    """n_seq random windows of seq_len steps, laid out sequence after sequence (as the LSTM wants)."""
    sizes = np.array([len(s["act"]) for s in segments], np.float64)
    picks = rng.choice(len(segments), n_seq, p=sizes / sizes.sum())
    obs = {k: [] for k in segments[0]["obs"]}
    act, w, starts = [], [], []
    for i in picks:
        s = segments[i]
        n = len(s["act"])
        start = int(rng.integers(0, max(1, n - seq_len + 1)))
        idx = np.arange(start, start + seq_len).clip(max=n - 1)
        valid = (np.arange(start, start + seq_len) < n).astype(np.float32)
        for k in obs:
            obs[k].append(s["obs"][k][idx])
        act.append(s["act"][idx])
        w.append(s["w"][idx] * valid)
        st = np.zeros(seq_len, np.float32)
        st[0] = 1
        starts.append(st)
    t = lambda a: torch.as_tensor(np.concatenate(a), device=device)
    return {k: t(v) for k, v in obs.items()}, t(act), t(w), t(starts)


def lstm_states(policy, n_seq, device):
    shape = (policy.lstm_actor.num_layers, n_seq, policy.lstm_actor.hidden_size)
    z = lambda: torch.zeros(shape, device=device)
    return RNNStates((z(), z()), (z(), z()))


def loss(policy, obs, act, w, starts, n_seq):
    _, logp, entropy = policy.evaluate_actions(obs, act, lstm_states(policy, n_seq, act.device), starts)
    return -(logp * w).sum() / w.sum().clamp(min=1), entropy.mean()


@torch.no_grad()
def accuracy(policy, obs, act, w, starts, n_seq):
    h = lstm_states(policy, n_seq, act.device).pi
    features = policy.extract_features(obs)
    if isinstance(features, tuple):
        features = features[0]
    latent, _ = policy._process_sequence(features, h, starts, policy.lstm_actor)
    dist = policy._get_action_dist_from_latent(policy.mlp_extractor.forward_actor(latent))
    pred = torch.stack([d.probs.argmax(-1) for d in dist.distribution], dim=1)
    hit = (pred == act).float() * w[:, None]
    return (hit.sum(0) / w.sum().clamp(min=1)).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="*", help="only this server's recordings")
    ap.add_argument("--player", default="*", help="only this player's recordings")
    ap.add_argument("--updates", type=int, default=3000)
    ap.add_argument("--seqs", type=int, default=16, help="sequences per batch")
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "agent" / "bc.zip")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.set_num_threads(4)

    files = sorted(p for p in RECORDINGS.glob(f"{args.server}/{args.player}/*.jsonl.gz") if p.parts[-3] != "tables")
    if not files:
        raise SystemExit(f"no recordings in {RECORDINGS}/{args.server}/{args.player}/")
    table_hash, segments = None, []
    for f in files:
        h, segs = load_recording(f)
        if table_hash is None:
            table_hash = h
        if h != table_hash:
            print(f"  skipping {f.relative_to(RECORDINGS)}: another game version (table {h})")
            continue
        steps = sum(len(s["act"]) for s in segs)
        print(f"  {f.relative_to(RECORDINGS)}: {steps} steps in {len(segs)} part(s)")
        segments += segs
    total = sum(len(s["act"]) for s in segments)
    if not total:
        raise SystemExit("the recordings are too short to learn from")
    print(f"{total} steps ({total * spec.FRAME_SKIP / 20 / 60:.1f} min of play), feature table {table_hash}")

    rng = np.random.default_rng(0)
    # Hold out the last 10% of every part: with few recordings, holding out whole ones wastes too much.
    train, val = [], []
    cut_out = lambda s, sl: {"act": s["act"][sl], "w": s["w"][sl], "obs": {k: v[sl] for k, v in s["obs"].items()}}
    for s in segments:
        cut = int(len(s["act"]) * 0.9)
        train.append(cut_out(s, slice(0, cut)))
        val.append(cut_out(s, slice(cut, None)))
    val_batches = [batch(val, args.seqs, args.seq_len, rng, args.device) for _ in range(4)]

    model = make_model(DummyVecEnv([SpacesEnv]), spec.Table.load(table_hash), device=args.device)
    policy = model.policy
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-4)
    start, best = time.time(), float("inf")
    for u in range(1, args.updates + 1):
        policy.train()
        obs, act, w, starts = batch(train, args.seqs, args.seq_len, rng, args.device)
        pi_loss, ent = loss(policy, obs, act, w, starts, args.seqs)
        opt.zero_grad()
        (pi_loss - 0.001 * ent).backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        if u % 100 == 0 or u == args.updates:
            policy.eval()
            held, acc = 0.0, 0.0
            with torch.no_grad():
                for vb in val_batches:
                    held += loss(policy, *vb, args.seqs)[0].item() / len(val_batches)
                    acc += accuracy(policy, *vb, args.seqs) / len(val_batches)
            accs = " ".join(f"{n[:5]} {a:.0%}" for n, a in zip(spec.ACTION_NAMES, acc))
            mark = ""
            if held < best:
                best, mark = held, "  ← best so far, saved"
                args.out.parent.mkdir(parents=True, exist_ok=True)
                model.save(args.out)
            print(f"{u:5d}  train {pi_loss.item():.3f}  held-out {held:.3f}{mark}  {time.time() - start:.0f}s\n       {accs}")
    print(f"saved the best (held-out {best:.3f}) as {args.out}")


if __name__ == "__main__":
    main()
