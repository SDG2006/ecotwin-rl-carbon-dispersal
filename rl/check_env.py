"""Sanity-check script for the multi-agent SUMO-RL parallel environment."""

from pathlib import Path
import sumo_rl

# Resolve simulation network and route files relative to the repository root
REPO_ROOT = Path(__file__).resolve().parent.parent
NET_FILE = REPO_ROOT / "simulation" / "grid.net.xml"
ROUTE_FILE = REPO_ROOT / "simulation" / "grid.rou.xml"


def main() -> None:
    # Create the multi-agent PettingZoo parallel environment
    env = sumo_rl.parallel_env(
        net_file=str(NET_FILE),
        route_file=str(ROUTE_FILE),
        use_gui=False,
        num_seconds=300,
        delta_time=10,
    )

    total_reward = 0.0
    num_agents = 0

    try:
        # Reset the environment and record the active traffic-light agent count
        _, _ = env.reset()
        num_agents = len(env.agents)

        # Run one full episode using random actions for every active agent
        while env.agents:
            actions = {
                agent: env.action_space(agent).sample()
                for agent in env.agents
            }
            _, rewards, _, _, _ = env.step(actions)
            total_reward += sum(rewards.values())
    finally:
        # Always close the SUMO environment cleanly
        env.close()

    # Print agent count and cumulative reward across all agents and steps
    print(f"Traffic-light agents: {num_agents}")
    print(f"Total reward: {total_reward:.4f}")


if __name__ == "__main__":
    main()
