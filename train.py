"""Train one PPO policy, shared by all traffic lights, on the SUMO grid."""

from pathlib import Path

import sumo_rl
import supersuit as ss
from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import VecMonitor

REPO_ROOT = Path(__file__).resolve().parent
NET_FILE = REPO_ROOT / "simulation" / "grid.net.xml"
ROUTE_FILE = REPO_ROOT / "simulation" / "grid.rou.xml"
MODEL_PATH = REPO_ROOT / "results" / "ppo_traffic"

TOTAL_TIMESTEPS = 50_000  # counted across all 4 lights


def main() -> None:
    set_random_seed(0)

    env = sumo_rl.parallel_env(
        net_file=str(NET_FILE),
        route_file=str(ROUTE_FILE),
        use_gui=False,
        num_seconds=300,
        delta_time=10,
        additional_sumo_cmd="--no-step-log",
    )
    # SuperSuit expects this attribute, which sumo-rl does not set
    env.unwrapped.render_mode = None

    # Treat each traffic light as one copy of the same environment
    vec_env = ss.pettingzoo_env_to_vec_env_v1(env)
    vec_env = ss.concat_vec_envs_v1(vec_env, 1, num_cpus=0, base_class="stable_baselines3")
    vec_env = VecMonitor(vec_env)  # reports the average episode reward

    try:
        model = PPO("MlpPolicy", vec_env, n_steps=240, batch_size=96, verbose=1)
        model.learn(total_timesteps=TOTAL_TIMESTEPS)
        model.save(MODEL_PATH)
    finally:
        vec_env.close()

    print(f"Model saved to {MODEL_PATH}.zip")


if __name__ == "__main__":
    main()
