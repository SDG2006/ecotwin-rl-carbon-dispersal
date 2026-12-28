\# Devlog



\## Day 1 - Setup

\- Built: installed SUMO, Python 3.12, Git; created project folders

\- Broke: git push said "not a git repository" because I was in the wrong folder

\- Learned: always cd into the repo before running git commands



\## Day 2 - First simulation

\- Built: 2x2 SUMO grid with 4 traffic lights and 300 cars

\- Broke: random trips gave 74 warnings; a bare grid has no entry or exit roads

\- Learned: attach border roads (grid.attach-length) so trips have a start and an end

Day 3 - Reading the traffic from Python
Built: virtual environment, requirements.txt, run_baseline.py that counts waiting cars every 10 s
Learned: traci lets Python read a running SUMO simulation
Day 4 - Baseline emissions
Built: baseline script now logs waiting cars and CO2 to results/baseline.csv
Result: with fixed-timer lights, average waiting cars = 49.10 and total CO2 = 58,136 g over 300 s. The RL agent must beat both



## Day 6 and 7 - PPO training and cleanup

- Built: EcoTwin wrapper, PPO training script and evaluation script for the 4 traffic lights
- Broke: a second training script landed in the wrong folder, so I removed it
- Learned: keep one training script, and compare policies on the same SUMO seeds

## Day 9 - Trained model

- Built: added the trained PPO model so others can reproduce the results
- Learned: keep the model with the code that evaluates it

## Day 9 - Live dashboard

- Built: live fixed timer vs PPO dashboard with FastAPI, WebSockets and a CO2 heatmap
