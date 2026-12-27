"""Draw a bar chart comparing the policies in results/eval_results.csv."""

import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")  # save to a file without opening a window
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = REPO_ROOT / "results" / "eval_results.csv"
PNG_PATH = REPO_ROOT / "results" / "comparison.png"

POLICIES = ["fixed_timer", "random", "ppo"]
LABELS = ["Fixed timer", "Random", "PPO"]
METRICS = [
    ("avg_halting_vehicles", "Average waiting cars", "{:.1f}"),
    ("total_co2_g", "Total CO2 (g)", "{:,.0f}"),
]


def main() -> None:
    with CSV_PATH.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    seeds = len({row["seed"] for row in rows})

    fig, axes = plt.subplots(1, len(METRICS), figsize=(10, 4))
    for ax, (column, title, fmt) in zip(axes, METRICS):
        values = [mean(float(r[column]) for r in rows if r["policy"] == p) for p in POLICIES]
        bars = ax.bar(LABELS, values, color=["#8c8c8c", "#d9a441", "#2e8b57"])
        ax.bar_label(bars, labels=[fmt.format(v) for v in values])
        ax.set_title(f"{title} (lower is better)")
        ax.margins(y=0.12)

    fig.suptitle(f"EcoTwin: mean over {seeds} SUMO seed(s), 300 s per run")
    fig.tight_layout()
    fig.savefig(PNG_PATH, dpi=150)
    print(f"Chart saved to {PNG_PATH}")


if __name__ == "__main__":
    main()
