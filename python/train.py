"""Reinforcement learning (RecurrentPPO), learning while playing: 8 bots on each training server.

    uv run train.py --init ../models/agent/bc.zip   # first run: start from behaviour cloning
    uv run train.py --resume                        # carry on from models/agent/latest.zip
    uv run train.py                                 # from scratch (no demonstrations)
Options: --steps 100000000 --stage 1 --servers 16 --bots 8 --tick-rate 10000
Stop with Ctrl+C, or `pkill -INT -f '[t]rain\\.py'`: it saves latest.zip on the way out.

There are two copies of the network. The player drives the bots and fills one batch of
experience while the learner trains on the previous batch in a background thread (on the GPU);
then the learner's new weights go to the player and the batches swap. So the bots never stand
still while it learns. The price: each batch is learned from by weights one update newer than
the ones that played it, which PPO's clipping copes with (as in asynchronous PPO).

Saves models/agent/latest.zip after every update (play.py picks it up), a numbered checkpoint
every 1M steps, and TensorBoard logs in runs/ (`uv run tensorboard --logdir ../runs`): besides
the reward, reward/* splits each episode's reward by source (survival, progress, side_effects,
guidance), the mine/* graphs count blocks, ores, distance, depth, hurts and deaths, and
time/waiting_for_learner_seconds shows whether the bots ever had to wait for learning. gpu/ shows
how hard the GPU works (busy %), the whole card's memory (desktop included) and training's own peak.
"""

import argparse
import copy
import signal
import subprocess
import threading
import time
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import safe_mean
from stable_baselines3.common.vec_env import VecMonitor

from mc_env import MultiBotVecEnv
from model import PPO_KWARGS, attach_table, make_model
from tasks import StripMine

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models" / "agent"
RUNS = ROOT / "runs"
# Bridge ports of the training servers in server/compose.yaml. With --servers 15 the last one
# (mc-ai-16, bridge 5570, game 25582) stays free for play.py.
PORTS = list(range(5555, 5571))
CHECKPOINT_EVERY = 1_000_000


class GpuWatch(threading.Thread):
    """Samples the GPU once a second (nvidia-smi: busy % and the whole card's memory, desktop
    included) for the gpu/ graphs; one mean and peak per update. Off without an NVIDIA GPU."""

    def __init__(self):
        super().__init__(daemon=True)
        self.samples, self.lock = [], threading.Lock()
        self.ok = torch.cuda.is_available()

    def run(self):
        while self.ok:
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                      "--format=csv,noheader,nounits", "-i", str(torch.cuda.current_device())],
                                     capture_output=True, text=True, timeout=5).stdout
                busy, used = (float(x) for x in out.split(","))
                with self.lock:
                    self.samples.append((busy, used))
            except (OSError, ValueError, subprocess.SubprocessError):
                self.ok = False  # no nvidia-smi: stop quietly
            time.sleep(1)

    def flush(self, logger):
        if not torch.cuda.is_available():
            return
        with self.lock:
            samples, self.samples = self.samples, []
        if samples:
            busy = [b for b, _ in samples]
            logger.record("gpu/busy_percent", float(np.mean(busy)))
            logger.record("gpu/card_memory_mb", max(u for _, u in samples))
        # What training itself holds: its peak this update, and what PyTorch keeps reserved.
        logger.record("gpu/training_peak_mb", torch.cuda.max_memory_allocated() / 2**20)
        logger.record("gpu/training_reserved_mb", torch.cuda.memory_reserved() / 2**20)
        torch.cuda.reset_peak_memory_stats()


class Metrics(BaseCallback):
    """Collects the task's per-episode numbers (mine/blocks ...) while the player plays."""

    def __init__(self):
        super().__init__()
        self.sums = defaultdict(list)

    def _on_step(self):
        for info in self.locals["infos"]:
            for k, v in (info.get("metrics") or {}).items():
                self.sums[k].append(v)
        return True

    def flush(self, logger, prefix):
        for k, vals in self.sums.items():
            logger.record(k if "/" in k else f"{prefix}/{k}", float(np.mean(vals)))
        self.sums.clear()


class Learner(threading.Thread):
    """One PPO update of `model` on its current rollout buffer, in the background."""

    def __init__(self, model):
        super().__init__(daemon=True)
        self.model = model
        self.error = None

    def run(self):
        try:
            self.model.train()
        except BaseException as e:  # handed to the main thread
            self.error = e


def save(model, path):
    tmp = path.with_suffix(".tmp.zip")
    model.save(tmp)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100_000_000)
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--servers", type=int, default=16)
    ap.add_argument("--bots", type=int, default=8, help="bots per server")
    ap.add_argument("--tick-rate", type=float, default=10_000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--resume", action="store_true", help="continue from models/agent/latest.zip")
    ap.add_argument("--init", type=Path, help="start from these weights, e.g. bc.zip")
    args = ap.parse_args()

    torch.set_num_threads(2)  # leave the CPU to the Minecraft servers
    MODELS.mkdir(parents=True, exist_ok=True)
    env = VecMonitor(MultiBotVecEnv(PORTS[:args.servers], args.bots, partial(StripMine, args.stage), args.tick_rate))
    latest = MODELS / "latest.zip"
    start = latest if args.resume else args.init
    if start:
        # The PPO settings come from model.py, not the saved file, so changes there apply on resume.
        model = RecurrentPPO.load(start, env=env, device=args.device, tensorboard_log=str(RUNS), **PPO_KWARGS)
        attach_table(model, env.unwrapped.table)
        print(f"starting from {start} ({model.num_timesteps} steps so far)")
    else:
        model = make_model(env, env.unwrapped.table, device=args.device, tensorboard_log=str(RUNS))

    total, _ = model._setup_learn(args.steps, None, reset_num_timesteps=not args.resume,
                                  tb_log_name=f"mine_stage{args.stage}")
    # The player: the same model object, but its own network copy and its own batch.
    player = copy.copy(model)
    player.policy = copy.deepcopy(model.policy)
    buffers = [model.rollout_buffer, copy.deepcopy(model.rollout_buffer)]
    metrics = Metrics()
    metrics.init_callback(player)
    n_steps = model.n_steps
    next_checkpoint = (model.num_timesteps // CHECKPOINT_EVERY + 1) * CHECKPOINT_EVERY

    gpu = GpuWatch()
    gpu.start()
    learner = None
    try:
        print("playing the first batch ...")
        player.collect_rollouts(env, metrics, buffers[0], n_steps)
        k = 0
        while player.num_timesteps < total:
            t0 = time.time()
            model.num_timesteps = player.num_timesteps
            model._update_current_progress_remaining(model.num_timesteps, total)
            model.rollout_buffer = buffers[k % 2]
            learner = Learner(model)
            learner.start()
            player.collect_rollouts(env, metrics, buffers[(k + 1) % 2], n_steps)
            t_play = time.time() - t0
            learner.join()
            t_wait = time.time() - t0 - t_play
            if learner.error:
                raise learner.error
            player.policy.load_state_dict(model.policy.state_dict())
            k += 1

            model.num_timesteps = player.num_timesteps
            log = model.logger
            elapsed = max(1e-9, (time.time_ns() - model.start_time) / 1e9)
            if player.ep_info_buffer:
                log.record("rollout/ep_rew_mean", safe_mean([e["r"] for e in player.ep_info_buffer]))
                log.record("rollout/ep_len_mean", safe_mean([e["l"] for e in player.ep_info_buffer]))
            metrics.flush(log, "mine")
            gpu.flush(log)
            log.record("time/fps", int((model.num_timesteps - model._num_timesteps_at_start) / elapsed))
            log.record("time/play_seconds", t_play)
            log.record("time/waiting_for_learner_seconds", t_wait)
            log.record("time/total_timesteps", model.num_timesteps, exclude="tensorboard")
            log.dump(step=model.num_timesteps)
            save(model, latest)
            if model.num_timesteps >= next_checkpoint:
                save(model, MODELS / f"ppo_{model.num_timesteps}_steps.zip")
                next_checkpoint += CHECKPOINT_EVERY
    except KeyboardInterrupt:
        print("stopping ...")
    finally:
        # A second Ctrl+C (uv run passes the signal on too) must not cut the final save short.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if learner is not None and learner.is_alive():
            learner.join()  # don't save half-updated weights
        model.num_timesteps = player.num_timesteps
        save(model, latest)
        env.close()
        print(f"saved {latest}")


if __name__ == "__main__":
    main()
