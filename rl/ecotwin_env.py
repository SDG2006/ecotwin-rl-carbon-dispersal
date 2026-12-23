"""Single-agent Gymnasium wrapper around sumo-rl for EcoTwin.

Why this wrapper exists
-----------------------
sumo-rl exposes the four traffic lights as a multi-agent environment, which
Stable-Baselines3 PPO cannot consume directly. Instead of adding a new RL
library, we wrap the multi-agent env as one Gymnasium env:

* observation = concatenation of the 4 per-light observations (4 x 11 = 44)
* action      = one green phase per light (MultiDiscrete([2, 2, 2, 2]))
* reward      = sum of the 4 per-light rewards (default: diff-waiting-time)

One shared PPO policy therefore controls all four lights at once. This keeps
the stack small (sumo-rl + SB3 only) and gives a fair comparison against the
fixed-timer baseline in simulation/run_baseline.py.

The wrapper also hooks every 1-second SUMO step to measure the same two
metrics as the baseline: average halting vehicles (sampled every 10 s) and
total CO2 in grams over the episode. Vehicle data is read through TraCI
subscriptions (one call per second) instead of one call per vehicle, which
keeps training fast on CPU.
"""

from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

REPO_ROOT = Path(__file__).resolve().parent.parent
NET_FILE = REPO_ROOT / "simulation" / "grid.net.xml"
ROUTE_FILE = REPO_ROOT / "simulation" / "grid.rou.xml"

# Keep these identical to simulation/run_baseline.py so numbers are comparable
HALTING_SPEED_THRESHOLD = 0.1  # m/s
LOG_INTERVAL = 10  # simulation seconds between halting-vehicle samples

# Quiet down SUMO's per-step console output during training
SUMOCMD_QUIET = "--no-step-log true --duration-log.disable true"


class EcoTwinEnv(gym.Env):
    """One shared-policy traffic-signal environment for the 2x2 grid."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        net_file: Path | str = NET_FILE,
        route_file: Path | str = ROUTE_FILE,
        num_seconds: int = 300,
        delta_time: int = 10,
        sumo_seed: int = 42,
        fixed_ts: bool = False,
        reward_fn: str = "diff-waiting-time",
    ) -> None:
        super().__init__()
        # Imported lazily so importing this module never starts SUMO by itself
        from sumo_rl import SumoEnvironment
        import traci.constants as tc

        self._tc = tc
        self._sumo_seed = sumo_seed
        self.env = SumoEnvironment(
            net_file=str(net_file),
            route_file=str(route_file),
            use_gui=False,
            num_seconds=num_seconds,
            delta_time=delta_time,
            single_agent=False,  # sumo-rl's single_agent mode only drives 1 of 4 lights
            reward_fn=reward_fn,
            add_system_info=False,  # we measure CO2/halting ourselves (much faster)
            add_per_agent_info=False,
            sumo_seed=sumo_seed,
            fixed_ts=fixed_ts,
            sumo_warnings=False,
            additional_sumo_cmd=SUMOCMD_QUIET,
        )

        # Traffic lights are controlled in this fixed order for every step
        self.ts_ids: list[str] = list(self.env.ts_ids)
        self._obs_dims = [int(self.env.observation_spaces(ts).shape[0]) for ts in self.ts_ids]
        self._act_nvec = [int(self.env.action_spaces(ts).n) for ts in self.ts_ids]

        # Joint observation: each light's Box(0, 1, (11,)) concatenated
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(sum(self._obs_dims),),
            dtype=np.float32,
        )
        # Joint action: pick the green phase (0 or 1) for every light
        self.action_space = spaces.MultiDiscrete(self._act_nvec)

        # Metric accumulators (filled by the per-second SUMO step hook below)
        self._co2_mg = 0.0
        self._halting_samples: list[int] = []
        self._sim_steps = 0
        self._step_length = 1.0
        self._last_vecs: dict[str, np.ndarray] = {}

        # sumo-rl calls self._sumo_step() once per simulated second. Overriding
        # it on the instance lets us observe every second, not just each
        # 10-second RL step, which matches the baseline's CO2 integration.
        self._orig_sumo_step = self.env._sumo_step
        self.env._sumo_step = self._sumo_step_with_metrics

    # ------------------------------------------------------------------ hooks
    def _sumo_step_with_metrics(self) -> None:
        self._orig_sumo_step()
        sim = self.env.sumo
        tc = self._tc
        self._sim_steps += 1

        # Vehicles that departed during this step: they have no subscription
        # result yet, so read this step's values directly and subscribe them
        # for all following steps.
        new_vehs = sim.simulation.getDepartedIDList()
        new_set = set(new_vehs)
        want_halting = (
            abs(self._sim_steps * self._step_length % LOG_INTERVAL) < 1e-6
        )

        co2_mg_s = 0.0
        halting = 0
        for veh, values in sim.vehicle.getAllSubscriptionResults().items():
            if veh in new_set:
                continue
            co2_mg_s += values.get(tc.VAR_CO2EMISSION, 0.0)
            if want_halting and values.get(tc.VAR_SPEED, 0.0) < HALTING_SPEED_THRESHOLD:
                halting += 1
        for veh in new_vehs:
            co2_mg_s += sim.vehicle.getCO2Emission(veh)
            if want_halting and sim.vehicle.getSpeed(veh) < HALTING_SPEED_THRESHOLD:
                halting += 1
            sim.vehicle.subscribe(veh, (tc.VAR_CO2EMISSION, tc.VAR_SPEED))

        self._co2_mg += co2_mg_s * self._step_length
        if want_halting:
            self._halting_samples.append(halting)

    # ------------------------------------------------------------------ helpers
    def _flatten_obs(self, obs_dict: dict[str, np.ndarray]) -> np.ndarray:
        """Concatenate per-light observations; reuse the last value if a
        light did not produce a fresh observation on this step."""
        parts = []
        for ts, dim in zip(self.ts_ids, self._obs_dims):
            vec = obs_dict.get(ts)
            if vec is None:
                vec = self._last_vecs.get(ts, np.zeros(dim, dtype=np.float32))
            else:
                vec = np.asarray(vec, dtype=np.float32)
                self._last_vecs[ts] = vec
            parts.append(vec)
        return np.concatenate(parts).astype(np.float32, copy=False)

    @property
    def episode_metrics(self) -> dict[str, float]:
        """Same summary numbers as simulation/run_baseline.py."""
        return {
            "avg_halting_vehicles": float(np.mean(self._halting_samples))
            if self._halting_samples
            else 0.0,
            "total_co2_g": self._co2_mg / 1000.0,
        }

    # -------------------------------------------------------------- gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._co2_mg = 0.0
        self._halting_samples = []
        self._sim_steps = 0
        self._last_vecs = {}
        obs_dict = self.env.reset(seed=seed)
        self._step_length = float(self.env.sumo.simulation.getDeltaT())
        info = dict(self.episode_metrics)
        return self._flatten_obs(obs_dict), info

    def step(self, action):
        action_arr = np.asarray(action).astype(int).reshape(-1)
        if action_arr.shape[0] != len(self.ts_ids):
            raise ValueError(
                f"Expected {len(self.ts_ids)} actions (one per light), got {action_arr.shape[0]}"
            )
        actions = {ts: int(a) for ts, a in zip(self.ts_ids, action_arr)}
        obs_dict, rewards_dict, dones_dict, info = self.env.step(actions)

        obs = self._flatten_obs(obs_dict)
        # sumo-rl only returns rewards for lights that acted this step
        reward = float(sum(rewards_dict.get(ts, 0.0) for ts in self.ts_ids))
        terminated = False
        truncated = bool(dones_dict.get("__all__", False))

        info = dict(info)
        info.update(self.episode_metrics)
        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        self.env.close()
