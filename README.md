# EcoTwin: RL Traffic Signal Control

A reinforcement learning agent that controls 4 traffic lights in a simulated 2×2 SUMO city grid to reduce waiting vehicles and total vehicle CO2 emissions.

## Results

Averaged over **5 SUMO seeds** (`23423, 1, 2, 3, 4`), **300 s per run**, from [results/eval_results.csv](results/eval_results.csv):

| Policy | Avg waiting cars | Total CO2 (g) | Episode reward |
| --- | ---: | ---: | ---: |
| Fixed timer | 48.95 ± 2.66 | 58,114.39 ± 909.99 | -46.16 ± 11.17 |
| Random | 36.29 ± 2.66 | 54,180.16 ± 590.68 | -28.44 ± 4.01 |
| **PPO (ours)** | **18.66 ± 1.09** | **48,800.74 ± 1,192.52** | **-6.60 ± 1.21** |

- **PPO vs. fixed timer:** **-61.9%** average waiting cars, **-16.0%** total CO2
- **PPO vs. random:** **-48.6%** average waiting cars, **-9.9%** total CO2

![Policy comparison chart](results/comparison.png)

## How It Works

- **Traffic simulator (`SUMO`):** Runs a headless 2×2 grid (`simulation/grid.net.xml`, `simulation/grid.rou.xml`) for 300 simulated seconds per episode.
- **RL wrapper (`sumo-rl` + `EcoTwinEnv`):** [rl/ecotwin_env.py](rl/ecotwin_env.py) wraps `sumo-rl`'s multi-agent environment into a single Gymnasium environment so Stable-Baselines3 can train one controller directly.
- **One controller for 4 lights:**
  - **Observation:** concatenated per-light features (`4 × 11 = 44` floats in `[0, 1]`).
  - **Action:** one green-phase choice (`0` or `1`) per light (`MultiDiscrete([2, 2, 2, 2])`), updated every `10` s.
  - **Reward:** sum of the 4 lights' `diff-waiting-time` rewards from `sumo-rl`.
- **Algorithm (`PPO`):** [rl/train_ppo.py](rl/train_ppo.py) trains a shared `MlpPolicy` (`[64, 64]`) using Stable-Baselines3 across `4` parallel SUMO processes. The saved model (`rl/models/ppo_ecotwin.zip`) trained for `30,720` total environment steps (~21 minutes on CPU; details in [results/ppo/train_summary.json](results/ppo/train_summary.json)).
- **Metrics:** Every 1-second SUMO step is read via TraCI subscriptions to match [simulation/run_baseline.py](simulation/run_baseline.py):
  - `avg_halting_vehicles`: mean count of vehicles with speed `< 0.1 m/s`, sampled every `10` s.
  - `total_co2_g`: total CO2 emitted (g) summed over all 300 one-second steps.

## Windows Setup and Run Commands

Requires **Windows**, **Python 3.12** (tested with 3.12.10), and **SUMO** installed with `sumo` available on `PATH`.

```powershell
# 1. Create virtual environment and install pinned packages
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Run the fixed-timer TraCI baseline (writes results\baseline.csv)
.venv\Scripts\python.exe simulation\run_baseline.py

# 3. Sanity-check the sumo-rl environment
.venv\Scripts\python.exe rl\check_env.py

# 4. Evaluate fixed timer, random, and the saved PPO model
#    (use --out to avoid overwriting results\eval_results.csv)
.venv\Scripts\python.exe rl\evaluate.py --out $env:TEMP\eval.csv

# 5. Re-generate the comparison chart from results\eval_results.csv
.venv\Scripts\python.exe rl\plot_results.py

# 6. (Optional) Re-train PPO from scratch (~21 min on CPU for 30k steps)
#    Use --out and --log-dir to keep the existing model and logs
.venv\Scripts\python.exe rl\train_ppo.py --timesteps 30000 --n-envs 4 --out $env:TEMP\ppo_new.zip --log-dir $env:TEMP\ppo_logs
```

> Default flags without `--out` / `--log-dir`: `rl\train_ppo.py` defaults to `--timesteps 20000 --n-envs 4` and saves to `rl\models\ppo_ecotwin.zip` and `results\ppo\`; `rl\evaluate.py` defaults to `--seeds 23423,1,2,3,4` and writes `results\eval_results.csv`.

## Live Dashboard

A **FastAPI** + WebSocket backend ([api/server.py](api/server.py)) streams two live SUMO simulations side by side (**Fixed timer** vs. **PPO agent** using `rl/models/ppo_ecotwin.zip`) to a single-page frontend ([frontend/index.html](frontend/index.html)).

Start the dashboard from the repo root:

```powershell
.venv\Scripts\python.exe -m uvicorn api.server:app
```

Then open <http://127.0.0.1:8000>. See [api/README.md](api/README.md) for endpoints and WebSocket commands.

- Shows real SUMO roads, moving vehicles (green moving, red stopped), traffic-light colours, CO2 emissions heatmaps, live waiting-car and CO2 counters, a live comparison banner, and a waiting-cars chart.
- Includes Start, Pause, Restart, speed (`1x`, `2x`, `5x`), and seed (`23423, 1, 2, 3, 4`) controls.
- Uses the same `EcoTwinEnv` metric calculations as `results/eval_results.csv` (nothing is hard-coded).

## Limitations

- Small 2×2 grid with 4 traffic lights only.
- Short 300-second simulation runs.
- Single fixed traffic demand file (`simulation/grid.rou.xml`).
- The RL reward optimizes waiting time (`diff-waiting-time`), not CO2 directly. CO2 drops here as a side effect of less idling.

## Planned (Not Built Yet)

- **Docker** setup.
