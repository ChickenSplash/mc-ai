"""Milestone 2: train PPO on WalkToGold against the training server (port 5555).

    uv run train.py [--steps 100000] [--tick-rate 10000] [--resume]

Saves models/walk_to_gold/latest.zip after every rollout (play.py watches it), a numbered
checkpoint every 10k steps, and TensorBoard logs in runs/:
    uv run tensorboard --logdir ../runs
"""

import argparse
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from walk_to_gold import WalkToGold

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models" / "walk_to_gold"
RUNS = ROOT / "runs"


class SaveLatest(BaseCallback):
    """Writes latest.zip after each rollout, atomically, so play.py never reads half a file."""

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        tmp = MODELS / "latest.tmp.zip"
        self.model.save(tmp)
        tmp.replace(MODELS / "latest.zip")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--tick-rate", type=float, default=10_000)
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--resume", action="store_true", help="continue from latest.zip")
    args = ap.parse_args()

    torch.set_num_threads(4)  # leave the CPU to the Minecraft servers
    MODELS.mkdir(parents=True, exist_ok=True)
    env = Monitor(WalkToGold(port=args.port, tick_rate=args.tick_rate))
    latest = MODELS / "latest.zip"
    if args.resume and latest.exists():
        model = PPO.load(latest, env=env, device=args.device, tensorboard_log=str(RUNS))
        print(f"resumed from {latest} at {model.num_timesteps} steps")
    else:
        model = PPO(
            "MlpPolicy", env,
            n_steps=1024, batch_size=256, n_epochs=10,
            learning_rate=3e-4, gamma=0.99, ent_coef=0.01,
            tensorboard_log=str(RUNS), device=args.device, verbose=1,
        )
    callbacks = [SaveLatest(), CheckpointCallback(save_freq=10_000, save_path=str(MODELS), name_prefix="ppo")]
    try:
        model.learn(total_timesteps=args.steps, callback=callbacks, tb_log_name="walk_to_gold",
                    reset_num_timesteps=not args.resume)
    finally:
        model.save(latest)
        env.close()
        print(f"saved {latest}")


if __name__ == "__main__":
    main()
