# EcoTwin Live Dashboard API

FastAPI + WebSocket backend ([server.py](server.py)) that runs two SUMO
`EcoTwinEnv` simulations side by side on the same seed (**Fixed timer** vs
**PPO agent** using `rl/models/ppo_ecotwin.zip`) and streams one frame per
simulated second to [../frontend/index.html](../frontend/index.html).

## Run on Windows

From the repository root:

```powershell
.venv\Scripts\python.exe -m uvicorn api.server:app
```

Then open <http://127.0.0.1:8000> in your browser.

## Endpoints

- `GET /` — serves `frontend/index.html`
- `GET /api/health` — simple health check (`{"status": "ok"}`)
- `GET /api/network` — road lanes, intersection shapes, and traffic-light stop lines read from `simulation/grid.net.xml`
- `WS /ws` — streams simulation frames and accepts `start`, `pause`, `restart`, `speed` (`1`, `2`, `5`), and `seed` (`23423`, `1`, `2`, `3`, `4`) commands

## Notes

- Requires the trained model at `rl/models/ppo_ecotwin.zip` and `sumo` on `PATH`.
- All waiting-car and CO2 numbers come directly from `EcoTwinEnv` (same calculation as `results/eval_results.csv`).
- Closing the browser tab, restarting, or stopping the server closes both SUMO processes cleanly.
