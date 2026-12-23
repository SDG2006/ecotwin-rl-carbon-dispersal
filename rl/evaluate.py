"""Compare fixed-timer, random and trained PPO traffic-light policies.

All policies run on the same SUMO seeds, and every episode uses the same
metrics as simulation/run_baseline.py:
  * avg_halting_vehicles : mean halting vehicles at 10 s samples (speed < 0.1 m/s)
  * total_co2_g           : CO2 integrated over all 300 one-second steps

Seed 23423 is SUMO's default seed, so the fixed_timer row for that seed
reproduces results/baseline.csv (49.10 avg waiting cars, 58,136 g CO2).
The other seeds show whether the PPO gain holds beyond that one episode.

Usage (from the repo root):
  .venv\\Scripts\\python.exe rl\\evaluate.py
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path

RL_DIR = Path(__file__).resolve().parent
REPO_ROOT = RL_DIR.parent
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

import numpy as np  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

from ecotwin_env import EcoTwinEnv  # noqa: E402

DEFAULT_MODEL = RL_DIR / "models" / "ppo_ecotwin.zip"
DEFAULT_CSV = REPO_ROOT / "results" / "eval_results.csv"
DEFAULT_SEEDS = "23423,1,2,3,4"  # 23423 = SUMO default seed used by baseline.csv
POLICIES = ("fixed_timer", "random", "ppo")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate EcoTwin traffic-light policies")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="trained PPO .zip")
    parser.add_argument("--seeds", default=DEFAULT_SEEDS, help="comma-separated SUMO seeds")
    parser.add_argument("--out", type=Path, default=DEFAULT_CSV, help="output CSV path")
    return parser.parse_args()


def run_episode(policy: str, seed: int, model: PPO | None = None) -> dict[str, float | int | str]:
    """Run one 300 s episode with the given policy and return its metrics."""
    env = EcoTwinEnv(fixed_ts=(policy == "fixed_timer"), sumo_seed=seed)
    rng = np.random.default_rng(seed)  # only used by the random policy
    total_reward = 0.0
    try:
        obs, _ = env.reset(seed=seed)
        while True:
            if policy == "fixed_timer":
                action = np.zeros(len(env.ts_ids), dtype=int)  # ignored by sumo-rl
            elif policy == "random":
                action = rng.integers(0, env.action_space.nvec)
            else:
                action, _ = model.predict(obs, deterministic=True)
            obs, reward, _, truncated, info = env.step(action)
            total_reward += reward
            if truncated:
                break
        return {
            "policy": policy,
            "seed": seed,
            "episode_reward": round(total_reward, 4),
            "avg_halting_vehicles": round(info["avg_halting_vehicles"], 3),
            "total_co2_g": round(info["total_co2_g"], 2),
        }
    finally:
        env.close()


def mean_std(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def main() -> None:
    args = parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    model = None
    if "ppo" in POLICIES:
        if not args.model.exists():
            raise SystemExit(
                f"Model not found: {args.model}\nTrain it first: "
                r".venv\Scripts\python.exe rl\train_ppo.py"
            )
        model = PPO.load(str(args.model), device="cpu")

    rows: list[dict] = []
    for policy in POLICIES:
        for seed in seeds:
            row = run_episode(policy, seed, model)
            rows.append(row)
            print(
                f"{policy:<11} seed={seed:<5} reward={row['episode_reward']:>8.2f} "
                f"avg_halting={row['avg_halting_vehicles']:>6.2f} "
                f"co2_g={row['total_co2_g']:>9.2f}",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # ---- summary table (mean +/- std across seeds) ----
    summary: dict[str, dict[str, float]] = {}
    print("\nPolicy       Avg halting cars       Total CO2 (g)          Episode reward")
    print("--------------------------------------------------------------------------------")
    for policy in POLICIES:
        policy_rows = [r for r in rows if r["policy"] == policy]
        h_mean, h_std = mean_std([r["avg_halting_vehicles"] for r in policy_rows])
        c_mean, c_std = mean_std([r["total_co2_g"] for r in policy_rows])
        r_mean, _ = mean_std([r["episode_reward"] for r in policy_rows])
        summary[policy] = {"halting": h_mean, "co2": c_mean, "reward": r_mean}
        print(
            f"{policy:<12} {h_mean:>6.2f} +/- {h_std:<5.2f}    "
            f"{c_mean:>9.2f} +/- {c_std:<8.2f}   {r_mean:>8.2f}"
        )

    fixed, ppo = summary["fixed_timer"], summary["ppo"]
    h_change = (ppo["halting"] - fixed["halting"]) / fixed["halting"] * 100
    c_change = (ppo["co2"] - fixed["co2"]) / fixed["co2"] * 100
    print(
        f"\nPPO vs fixed timer ({len(seeds)} seeds): "
        f"waiting cars {h_change:+.1f}% | CO2 {c_change:+.1f}%"
    )
    print(f"Per-seed results written to: {args.out}")


if __name__ == "__main__":
    main()
