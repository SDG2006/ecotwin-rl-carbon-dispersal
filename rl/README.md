# Reinforcement Learning

PPO (Stable-Baselines3) controls all four traffic lights of the 2x2 SUMO grid.

## Files
- `check_env.py` - sanity check of sumo-rl's 4-agent environment with random actions
- `ecotwin_env.py` - single-agent Gymnasium wrapper: one shared policy sees all 4 lights (44 features) and picks 4 green phases (`MultiDiscrete([2, 2, 2, 2])`); also measures halting cars and CO2 exactly like the baseline
- `train_ppo.py` - trains PPO (MlpPolicy [64, 64]) with parallel SUMO envs, saves the model and Monitor logs
- `evaluate.py` - compares fixed timers, random actions and PPO on the same SUMO seeds
- `models/ppo_ecotwin.zip` - trained model

## Commands (from the repo root)
```powershell
# quick environment check
.venv\Scripts\python.exe rl\check_env.py

# train (about 20 min on 8 CPU cores; use --n-envs 4 or 1 on smaller laptops)
.venv\Scripts\python.exe rl\train_ppo.py --timesteps 30000 --n-envs 8 --n-steps 128 --seed 42

# evaluate fixed timers vs random vs PPO
.venv\Scripts\python.exe rl\evaluate.py
```

## Why a single-agent wrapper?
sumo-rl is multi-agent (PettingZoo), which SB3 PPO cannot use directly, and
sumo-rl's own `single_agent=True` mode only drives the first traffic light.
The wrapper concatenates the 4 observations and sums the 4 rewards, so one
PPO policy is shared by all lights and SB3 works with no extra RL library.
