"""Train a PPO agent (Stable-Baselines3) on the EcoTwin 2x2 grid.

One shared policy controls all four traffic lights through EcoTwinEnv:
  observation -> 44 numbers (4 lights x 11 features)
  action      -> 4 green-phase choices (MultiDiscrete([2, 2, 2, 2]))

Usage (from the repo root):
  .venv\\Scripts\\python.exe rl\\train_ppo.py --timesteps 20000 --n-envs 4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Allow running this file from any working directory
RL_DIR = Path(__file__).resolve().parent
REPO_ROOT = RL_DIR.parent
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

import gymnasium  # noqa: E402
import sumo_rl  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv  # noqa: E402

from ecotwin_env import EcoTwinEnv  # noqa: E402

DEFAULT_MODEL_PATH = RL_DIR / "models" / "ppo_ecotwin.zip"
DEFAULT_LOG_DIR = REPO_ROOT / "results" / "ppo"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO on the EcoTwin 2x2 SUMO grid")
    parser.add_argument("--timesteps", type=int, default=20_000, help="total environment steps")
    parser.add_argument("--n-envs", type=int, default=4, help="parallel SUMO environments")
    parser.add_argument("--seed", type=int, default=42, help="base random seed")
    parser.add_argument("--n-steps", type=int, default=256, help="rollout steps per env per update")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4, help="PPO learning rate")
    parser.add_argument("--out", type=Path, default=DEFAULT_MODEL_PATH, help="model .zip path")
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR, help="training logs folder")
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="continue training from an existing model .zip (trains --timesteps more steps)",
    )
    return parser.parse_args()


def _display_path(path: Path) -> str:
    """Path relative to the repo root when possible (keeps summary.json portable)."""
    try:
        return str(path.resolve().relative_to(REPO_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def make_env(rank: int, seed: int, log_dir: Path):
    """Factory for one monitored EcoTwinEnv (one per worker process)."""

    def _init():
        env = EcoTwinEnv(sumo_seed=seed + rank)
        # Monitor writes <filename>.monitor.csv and overwrites files from older runs
        return Monitor(
            env,
            filename=str(log_dir / f"monitor_env{rank}"),
            info_keywords=("avg_halting_vehicles", "total_co2_g"),
        )

    return _init


def main() -> None:
    args = parse_args()
    args.out = args.out.resolve()
    args.log_dir = args.log_dir.resolve()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)

    env_fns = [make_env(rank, args.seed, args.log_dir) for rank in range(args.n_envs)]
    if args.n_envs == 1:
        vec_env = DummyVecEnv(env_fns)
    else:
        vec_env = SubprocVecEnv(env_fns, start_method="spawn")

    if args.resume is not None:
        if not args.resume.exists():
            raise SystemExit(f"Model to resume not found: {args.resume}")
        model = PPO.load(str(args.resume), env=vec_env, device="cpu")
        reset_num_timesteps = False
    else:
        model = PPO(
            "MlpPolicy",
            vec_env,
            seed=args.seed,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=10,
            learning_rate=args.lr,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs={"net_arch": [64, 64]},
            verbose=1,
        )
        reset_num_timesteps = True

    print(
        f"Training PPO for {args.timesteps:,} steps on {args.n_envs} env(s) "
        f"(rollout = {args.n_steps * args.n_envs:,} steps per update)"
    )
    start = time.time()
    try:
        model.learn(
            total_timesteps=args.timesteps,
            progress_bar=False,
            reset_num_timesteps=reset_num_timesteps,
        )
    finally:
        vec_env.close()
    elapsed = time.time() - start

    model.save(str(args.out))

    summary = {
        "algorithm": "PPO",
        "policy": "MlpPolicy [64, 64] (shared across 4 traffic lights)",
        "timesteps_this_run": args.timesteps,
        "total_timesteps_trained": int(model.num_timesteps),
        "resumed_from": str(args.resume) if args.resume is not None else None,
        "n_envs": args.n_envs,
        "seed": args.seed,
        "n_steps_per_env": args.n_steps,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "gamma": 0.99,
        "ent_coef": 0.01,
        "wall_time_seconds": round(elapsed, 1),
        "steps_per_second": round(args.timesteps / elapsed, 1),
        "model_path": _display_path(args.out),
        "versions": {
            "python": sys.version.split()[0],
            "stable_baselines3": __import__("stable_baselines3").__version__,
            "sumo_rl": sumo_rl.__version__,
            "gymnasium": gymnasium.__version__,
        },
    }
    summary_path = args.log_dir / "train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"\nSaved model: {args.out}")
    print(f"Training wall time: {elapsed:.1f}s ({summary['steps_per_second']} steps/s)")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
