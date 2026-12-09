"""Behaviour cloning: teach the network to copy recorded play before reinforcement learning.

    uv run bc.py [--player ChickenSplash] [--server creative] [--updates 3000]

Reads the recordings in recordings/<server>/<player>/*.jsonl.gz (the mod records every real
player on servers with MC_AI_RECORD=true) and trains the same network train.py uses to predict
what the player did at each step. Saves models/agent/bc.zip; start RL from it with
`uv run train.py --init ../models/agent/bc.zip`.

The accuracies it prints are per action part on held-out play (the last 10% of every recording):
how often its most likely choice matches the player's. Turning is noisy by nature.

What it learns from, step by step (each run prints the counts):
- Only survival and adventure play; the steps just before a death aren't copied.
- AFK: a minute or more of doing nothing is left out.
- Build printer: steps where blocks are placed faster than a person can (a schematic printer) are
  left out, with a few seconds either side.
- Fights count more: while a hostile mob is after the player or a creeper's fuse is running, and a
  few seconds either side, each step weighs FIGHT_WEIGHT times as much (not stacking).
- Recordings made with another feature table (another server's mods, an older mod version) are
  turned into the newest recording's table by name (spec.Remap), so they all train together.
- Spec v2 recordings (mod 0.4, 0.5) are repaired: riding is worked out from the mount moving with
  the player, and the right click that got them on (which those mods didn't record) is put back
  on the step whose crosshair was on the mount.
"""

import argparse
import gzip
import json
import time
import zlib
from collections import Counter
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
STEPS_PER_SECOND = 20 / spec.FRAME_SKIP
AFK_STEPS = int(60 * STEPS_PER_SECOND)       # this long doing nothing is AFK
PRINTER_PAD = int(5 * STEPS_PER_SECOND)      # dropped either side of a printer burst
FIGHT_PAD = int(3 * STEPS_PER_SECOND)        # counted either side of a fight moment
FIGHT_WEIGHT = 6.0
MOUNT_CLICK_LOOKBACK = 8                     # steps before getting on to look for the click
# Mounts and vehicles by name word (mods add their own boats and carts with these words).
RIDEABLE_WORDS = {"horse", "donkey", "mule", "llama", "pig", "strider", "camel", "ghast", "nautilus",
                  "boat", "raft", "minecart"}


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


def _windows(flags, pad):
    """flags widened by pad steps either side, and how many separate windows that makes."""
    out = np.zeros(len(flags), bool)
    for i in np.flatnonzero(flags):
        out[max(0, i - pad):i + pad + 1] = True
    return out, int(np.sum(out[1:] & ~out[:-1]) + (out[0] if len(out) else 0))


def infer_vehicle(raw, table):
    """Spec v2 snapshots have no riding flag: a mount or vehicle right under the player, moving with
    them, means they ride it. Adds `vehicle` and `s.riding` as spec v3 has them."""
    best = None
    for e in raw.get("ents", []):
        typ, ah, ri, up = e[0], e[4], e[5], e[6]
        name = table.ent_names[typ] if typ < len(table.ent_names) else ""
        if abs(ah) < 0.6 and abs(ri) < 0.6 and -2.0 < up < 0.2 and set(name.split("_")) & RIDEABLE_WORDS:
            if best is None or abs(up) < abs(best[6]):
                best = e
    raw["s"]["riding"] = best is not None
    if best is not None:
        raw["vehicle"] = [best[0], best[7], best[8], best[9]]


def _placed_count(prev, act, obs, table):
    """Blocks placed during a step: from the mod's events, or (before mod 0.5) from block items used
    up with no menu open and no click, drop or cursor that could explain it."""
    if "placed" in obs["ev"]:
        return len(obs["ev"]["placed"])
    if prev["menu"]["type"] != -1 or obs["menu"]["type"] != -1 or act["slot"] or act["drop"] or prev["cursor"][0] or obs["cursor"][0]:
        return 0
    before, after = spec.inventory_counts(prev), spec.inventory_counts(obs)
    return sum(n - after.get(i, 0) for i, n in before.items() if i and table.items[i][13] > 0 and n > after.get(i, 0))


def _fighting(raw, table):
    """A hostile mob targeting the player, or a creeper about to go off, within reach of the snapshot."""
    for e in raw.get("ents", []):
        typ, special, targeting = e[0], e[14], e[15]
        name = table.ent_names[typ] if typ < len(table.ent_names) else ""
        if targeting and table.ents[typ + 1][0] > 0:  # category 0: monster
            return True
        if name == "creeper" and special > 0:
            return True
    return False


def read_meta(path):
    """A recording's first line (its meta), or {} if nothing has reached the file yet."""
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.loads(f.readline()).get("meta", {})
    except (EOFError, OSError, ValueError, zlib.error):
        return {}


def load_recording(path, stats):
    """A recording as (table hash, [segments]); a segment is unbroken survival play (split at
    deaths and at time spent in creative or spectator mode). `stats` adds up what was filtered."""
    lines = read_lines(path)
    meta = lines[0].get("meta", {})
    table = spec.Table.load(meta["table"])
    old = meta.get("obs_version", 2) < 3
    segments, steps = [], []

    def close(died):
        if len(steps) >= 8:
            raws = [s["obs"] for s in steps]
            acts = np.stack([spec.from_mod(s["act"]) for s in steps])
            if old:
                for r in raws:
                    infer_vehicle(r, table)
                for i in range(1, len(raws)):
                    v = raws[i].get("vehicle")
                    if v and not raws[i - 1]["s"]["riding"]:
                        back = range(i - 1, max(-1, i - 1 - MOUNT_CLICK_LOOKBACK), -1)
                        if not any(acts[j][8] for j in back):
                            hit = next((j for j in back if raws[j]["target"][3] == v[0] + 1), None)
                            if hit is not None:
                                acts[hit][8] = 1
                                stats["mount clicks restored"] += 1
            obs, prev = [], spec.NOOP
            for r, a in zip(raws, acts):
                obs.append(spec.encode(r, "play", None, prev))
                prev = a
            w = np.ones(len(steps), np.float32)
            if died:
                w[-DEATH_BLANK:] = 0
            # AFK: long runs of the no-op action.
            idle = np.array([not (a[0] != 1 or a[1] != 1 or a[2] or abs(s["act"]["yaw"]) > 0.5
                                  or abs(s["act"]["pitch"]) > 0.5 or a[7] or a[8] or a[9:].any())
                             for a, s in zip(acts, steps)])
            run = 0
            for i in range(len(idle) + 1):
                if i < len(idle) and idle[i]:
                    run += 1
                    continue
                if run >= AFK_STEPS:
                    w[i - run:i] = 0
                    stats["AFK steps dropped"] += run
                run = 0
            # Build printer: more than one block placed in a step.
            # The events in snapshot i + 1 are what happened during step i (the last step has none to show).
            burst = np.array([i + 1 < len(raws) and _placed_count(raws[i], steps[i]["act"], raws[i + 1], table) >= 2
                              for i in range(len(raws))])
            printer, n = _windows(burst, PRINTER_PAD)
            w[printer] = 0
            stats["printer windows dropped"] += n
            stats["printer steps dropped"] += int(printer.sum())
            # Fights count more.
            fight, n = _windows(np.array([_fighting(r, table) for r in raws]), FIGHT_PAD)
            w[fight & (w > 0)] *= FIGHT_WEIGHT
            stats["fight windows"] += n
            stats["fight steps"] += int((fight & (w > 0)).sum())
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
    # Everything is turned into the table of the newest recording (its file name is when it started).
    files = [f for f in files if read_meta(f).get("table")]
    if not files:
        raise SystemExit("no recordings with any lines yet")
    table_hash = read_meta(max(files, key=lambda f: f.name))["table"]
    target = spec.Table.load(table_hash)
    remaps, segments = {}, []
    stats = Counter()
    for f in files:
        h, segs = load_recording(f, stats)
        note = ""
        if h != table_hash:
            if h not in remaps:
                remaps[h] = spec.Remap(spec.Table.load(h), target)
                for kind, names in remaps[h].missing.items():
                    if names:
                        print(f"  table {h}: {len(names)} {kind} not in {table_hash}, read as nothing: {', '.join(names[:8])}")
            for seg in segs:
                remaps[h](seg["obs"])
            note = f" (table {h} turned into {table_hash})"
        steps = sum(len(s["act"]) for s in segs)
        print(f"  {f.relative_to(RECORDINGS)}: {steps} steps in {len(segs)} part(s){note}")
        segments += segs
    total = sum(len(s["act"]) for s in segments)
    if not total:
        raise SystemExit("the recordings are too short to learn from")
    print(f"{total} steps ({total * spec.FRAME_SKIP / 20 / 60:.1f} min of play), feature table {table_hash}")
    print("  " + ", ".join(f"{k}: {v}" for k, v in sorted(stats.items())) if stats else "  nothing filtered")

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
