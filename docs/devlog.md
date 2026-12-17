\# Devlog



\## Day 1 - Setup

\- Built: installed SUMO, Python 3.12, Git; created project folders

\- Broke: git push said "not a git repository" because I was in the wrong folder

\- Learned: always cd into the repo before running git commands



\## Day 2 - First simulation

\- Built: 2x2 SUMO grid with 4 traffic lights and 300 cars

\- Broke: random trips gave 74 warnings; a bare grid has no entry or exit roads

\- Learned: attach border roads (grid.attach-length) so trips have a start and an end

