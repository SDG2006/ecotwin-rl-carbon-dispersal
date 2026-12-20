"""Baseline headless SUMO simulation runner using TraCI."""

import csv
from pathlib import Path
import sumolib
import traci

# Resolve paths relative to this script so it works from any working directory
SIM_DIR = Path(__file__).resolve().parent
CONFIG_PATH = SIM_DIR / "grid.sumocfg"
RESULTS_PATH = SIM_DIR.parent / "results" / "baseline.csv"

TOTAL_STEPS = 300
LOG_INTERVAL = 10
HALTING_SPEED_THRESHOLD = 0.1  # m/s


def main() -> None:
    # Locate the headless SUMO binary (not sumo-gui) and start TraCI
    sumo_binary = sumolib.checkBinary("sumo")
    traci.start([sumo_binary, "-c", str(CONFIG_PATH)])

    rows: list[tuple[float, int, float]] = []
    total_co2_mg = 0.0

    try:
        step_length = traci.simulation.getDeltaT()

        # Step through the simulation for 300 steps
        for step in range(1, TOTAL_STEPS + 1):
            traci.simulationStep()

            vehicle_ids = traci.vehicle.getIDList()
            # Sum instantaneous CO2 emission (mg/s) across all active vehicles
            co2_mg_s = sum(traci.vehicle.getCO2Emission(veh_id) for veh_id in vehicle_ids)
            total_co2_mg += co2_mg_s * step_length

            # Every 10 steps, record time, halting vehicle count, and total CO2 emission
            if step % LOG_INTERVAL == 0:
                sim_time = traci.simulation.getTime()
                halting_count = sum(
                    1
                    for veh_id in vehicle_ids
                    if traci.vehicle.getSpeed(veh_id) < HALTING_SPEED_THRESHOLD
                )
                rows.append((sim_time, halting_count, co2_mg_s))
                print(
                    f"Time: {sim_time:.1f}s | Halting vehicles: {halting_count} "
                    f"| CO2: {co2_mg_s:.2f} mg/s"
                )
    finally:
        # Close the TraCI connection cleanly when finished or on error
        traci.close()

    # Ensure the results directory exists and write the CSV with a header row
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["time", "halting_vehicles", "co2_mg_s"])
        writer.writerows(rows)

    # Print a one-line summary using recorded halting counts and total CO2 in grams
    avg_halting = sum(row[1] for row in rows) / len(rows) if rows else 0.0
    total_co2_g = total_co2_mg / 1000.0
    print(f"Summary | Avg halting vehicles: {avg_halting:.2f} | Total CO2: {total_co2_g:.2f} g")


if __name__ == "__main__":
    main()
