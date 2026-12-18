"""Baseline headless SUMO simulation runner using TraCI."""

from pathlib import Path
import sumolib
import traci

# Resolve path to the SUMO configuration file relative to this script
CONFIG_PATH = Path(__file__).resolve().parent / "grid.sumocfg"
TOTAL_STEPS = 300
LOG_INTERVAL = 10
HALTING_SPEED_THRESHOLD = 0.1  # m/s


def main() -> None:
    # Locate the headless SUMO binary (not sumo-gui) and start TraCI
    sumo_binary = sumolib.checkBinary("sumo")
    traci.start([sumo_binary, "-c", str(CONFIG_PATH)])

    try:
        # Step through the simulation for 300 steps
        for step in range(1, TOTAL_STEPS + 1):
            traci.simulationStep()

            # Every 10 steps, compute and print simulation time and halting vehicle count
            if step % LOG_INTERVAL == 0:
                sim_time = traci.simulation.getTime()
                vehicle_ids = traci.vehicle.getIDList()
                halting_count = sum(
                    1
                    for veh_id in vehicle_ids
                    if traci.vehicle.getSpeed(veh_id) < HALTING_SPEED_THRESHOLD
                )
                print(f"Time: {sim_time:.1f}s | Halting vehicles: {halting_count}")
    finally:
        # Close the TraCI connection cleanly when finished or on error
        traci.close()


if __name__ == "__main__":
    main()
