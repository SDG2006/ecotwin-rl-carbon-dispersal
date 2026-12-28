"""FastAPI + WebSocket backend for the EcoTwin live comparison dashboard.

Runs two EcoTwinEnv instances side by side with the same SUMO seed:
  * Fixed timer (fixed_ts=True)
  * Trained PPO agent (rl/models/ppo_ecotwin.zip)

Streams one frame per simulated second over /ws while keeping all waiting-car
and CO2 math identical to rl/ecotwin_env.py and results/eval_results.csv.

Usage (from the repo root):
  .venv\\Scripts\\python.exe -m uvicorn api.server:app
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import sumolib
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from stable_baselines3 import PPO

REPO_ROOT = Path(__file__).resolve().parent.parent
RL_DIR = REPO_ROOT / "rl"
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

from ecotwin_env import HALTING_SPEED_THRESHOLD, EcoTwinEnv  # noqa: E402

NET_FILE = REPO_ROOT / "simulation" / "grid.net.xml"
MODEL_PATH = RL_DIR / "models" / "ppo_ecotwin.zip"
FRONTEND_FILE = REPO_ROOT / "frontend" / "index.html"

DEFAULT_SEED = 23423
ALLOWED_SEEDS = (23423, 1, 2, 3, 4)
ALLOWED_SPEEDS = (1, 2, 5)
MAX_SECONDS = 300

_model_lock = threading.Lock()
_cached_model: PPO | None = None
_network_cache: dict[str, Any] | None = None
_active_runners: set["DualSimRunner"] = set()


def get_ppo_model() -> PPO:
    """Load the saved PPO policy once and reuse it across sessions."""
    global _cached_model
    with _model_lock:
        if _cached_model is None:
            if not MODEL_PATH.exists():
                raise FileNotFoundError(
                    f"Trained PPO model not found at {MODEL_PATH}"
                )
            _cached_model = PPO.load(str(MODEL_PATH), device="cpu")
        return _cached_model


def load_network_geometry() -> dict[str, Any]:
    """Read real roads, intersections, and traffic-light positions from SUMO."""
    global _network_cache
    if _network_cache is not None:
        return _network_cache

    net = sumolib.net.readNet(str(NET_FILE))
    (min_x, min_y), (max_x, max_y) = net.getBBoxXY()

    lanes: list[dict[str, Any]] = []
    for edge in net.getEdges(withInternal=False):
        for lane in edge.getLanes():
            shape = [[round(x, 2), round(y, 2)] for x, y in lane.getShape()]
            lanes.append(
                {
                    "id": lane.getID(),
                    "shape": shape,
                    "width": round(float(lane.getWidth()), 2),
                }
            )

    junctions: list[dict[str, Any]] = []
    for node in net.getNodes():
        shape = node.getShape()
        if shape and len(shape) >= 3:
            junctions.append(
                {
                    "id": node.getID(),
                    "type": node.getType(),
                    "shape": [[round(x, 2), round(y, 2)] for x, y in shape],
                }
            )

    # Group each traffic light's controlled links by incoming lane so every
    # stop line shows the real current colour from TraCI.
    lights: list[dict[str, Any]] = []
    for tls in sorted(net.getTrafficLights(), key=lambda t: t.getID()):
        ts_id = tls.getID()
        by_lane: dict[str, list[int]] = {}
        for from_lane, _to_lane, link_index in tls.getConnections():
            by_lane.setdefault(from_lane.getID(), []).append(int(link_index))
        for lane_id, indices in sorted(by_lane.items()):
            end_x, end_y = net.getLane(lane_id).getShape()[-1]
            lights.append(
                {
                    "ts_id": ts_id,
                    "lane_id": lane_id,
                    "x": round(float(end_x), 2),
                    "y": round(float(end_y), 2),
                    "indices": sorted(indices),
                }
            )

    _network_cache = {
        "bbox": [round(float(min_x), 2), round(float(min_y), 2), round(float(max_x), 2), round(float(max_y), 2)],
        "lanes": lanes,
        "junctions": junctions,
        "lights": lights,
        "seeds": list(ALLOWED_SEEDS),
        "max_seconds": MAX_SECONDS,
    }
    return _network_cache


class StreamingEcoTwinEnv(EcoTwinEnv):
    """EcoTwinEnv subclass that records one visual snapshot per SUMO second.

    It delegates all waiting-car and CO2 math to EcoTwinEnv._sumo_step_with_metrics
    so dashboard numbers stay identical to results/eval_results.csv.
    """

    def __init__(self, *, sumo_seed: int, fixed_ts: bool) -> None:
        self._step_frames: list[dict[str, Any]] = []
        super().__init__(
            num_seconds=MAX_SECONDS,
            delta_time=10,
            sumo_seed=sumo_seed,
            fixed_ts=fixed_ts,
        )

    def _sumo_step_with_metrics(self) -> None:
        super()._sumo_step_with_metrics()
        sim = self.env.sumo
        tc = self._tc

        sub_results = sim.vehicle.getAllSubscriptionResults()
        vehicles: list[list[Any]] = []
        halting_now = 0

        for veh_id in sim.vehicle.getIDList():
            values = sub_results.get(veh_id)
            if values is not None:
                speed = float(values.get(tc.VAR_SPEED, 0.0))
                co2_mg_s = float(values.get(tc.VAR_CO2EMISSION, 0.0))
            else:
                speed = float(sim.vehicle.getSpeed(veh_id))
                co2_mg_s = float(sim.vehicle.getCO2Emission(veh_id))

            x, y = sim.vehicle.getPosition(veh_id)
            stopped = 1 if speed < HALTING_SPEED_THRESHOLD else 0
            halting_now += stopped
            vehicles.append([veh_id, round(x, 2), round(y, 2), stopped, round(co2_mg_s, 1)])

        lights = {ts_id: sim.trafficlight.getRedYellowGreenState(ts_id) for ts_id in self.ts_ids}
        metrics = self.episode_metrics

        self._step_frames.append(
            {
                "t": self._sim_steps,
                "halting_now": halting_now,
                "avg_halting_vehicles": round(metrics["avg_halting_vehicles"], 3),
                "total_co2_g": round(metrics["total_co2_g"], 2),
                "vehicles": vehicles,
                "lights": lights,
            }
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        self._step_frames = []
        return super().reset(seed=seed, options=options)

    def step_with_frames(self, action) -> tuple[Any, float, bool, bool, dict, list[dict[str, Any]]]:
        self._step_frames = []
        obs, reward, terminated, truncated, info = super().step(action)
        frames = self._step_frames
        self._step_frames = []
        return obs, reward, terminated, truncated, info, frames


class DualSimRunner:
    """Owns one fixed-timer env and one PPO env on a single worker thread."""

    def __init__(self, seed: int = DEFAULT_SEED) -> None:
        self.seed = seed
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ecotwin-sim")
        self._fixed_env: StreamingEcoTwinEnv | None = None
        self._ppo_env: StreamingEcoTwinEnv | None = None
        self._ppo_obs: np.ndarray | None = None
        self._model: PPO | None = None
        self._zero_action: np.ndarray | None = None
        self._buffer: deque[tuple[dict[str, Any], dict[str, Any]]] = deque()
        self._done = False
        self._episode_ended = False
        self._closed = False
        self.current_t = 0

    @property
    def done(self) -> bool:
        return self._done

    def _close_envs_sync(self) -> None:
        for attr in ("_fixed_env", "_ppo_env"):
            env = getattr(self, attr)
            setattr(self, attr, None)
            if env is not None:
                try:
                    env.close()
                except Exception:
                    pass

    def _reset_sync(self, seed: int) -> dict[str, Any]:
        self._close_envs_sync()
        self.seed = seed
        self._buffer.clear()
        self._done = False
        self._episode_ended = False
        self.current_t = 0

        if self._model is None:
            self._model = get_ppo_model()

        fixed_env = StreamingEcoTwinEnv(sumo_seed=seed, fixed_ts=True)
        try:
            ppo_env = StreamingEcoTwinEnv(sumo_seed=seed, fixed_ts=False)
        except Exception:
            try:
                fixed_env.close()
            except Exception:
                pass
            raise

        try:
            fixed_env.reset(seed=seed)
            ppo_obs, _ = ppo_env.reset(seed=seed)
        except Exception:
            for env in (fixed_env, ppo_env):
                try:
                    env.close()
                except Exception:
                    pass
            raise

        self._fixed_env = fixed_env
        self._ppo_env = ppo_env
        self._ppo_obs = ppo_obs
        self._zero_action = np.zeros(len(fixed_env.ts_ids), dtype=int)

        fixed_lights = {
            ts: fixed_env.env.sumo.trafficlight.getRedYellowGreenState(ts)
            for ts in fixed_env.ts_ids
        }
        ppo_lights = {
            ts: ppo_env.env.sumo.trafficlight.getRedYellowGreenState(ts)
            for ts in ppo_env.ts_ids
        }
        empty_side = {
            "t": 0,
            "halting_now": 0,
            "avg_halting_vehicles": 0.0,
            "total_co2_g": 0.0,
            "vehicles": [],
        }
        return {
            "t": 0,
            "max_seconds": MAX_SECONDS,
            "seed": seed,
            "done": False,
            "fixed": {**empty_side, "lights": fixed_lights},
            "ppo": {**empty_side, "lights": ppo_lights},
        }

    def _refill_sync(self) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        if self._episode_ended or self._fixed_env is None or self._ppo_env is None:
            return []

        assert self._model is not None and self._ppo_obs is not None and self._zero_action is not None
        ppo_action, _ = self._model.predict(self._ppo_obs, deterministic=True)

        _, _, _, fixed_trunc, _, fixed_frames = self._fixed_env.step_with_frames(self._zero_action)
        next_obs, _, _, ppo_trunc, _, ppo_frames = self._ppo_env.step_with_frames(ppo_action)
        self._ppo_obs = next_obs

        if fixed_trunc or ppo_trunc:
            self._episode_ended = True

        return list(zip(fixed_frames, ppo_frames))

    def _close_sync(self) -> None:
        self._close_envs_sync()
        self._buffer.clear()

    async def reset(self, seed: int) -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self._reset_sync, seed)

    async def next_frame(self) -> dict[str, Any] | None:
        if self._done:
            return None

        if not self._buffer:
            loop = asyncio.get_running_loop()
            pairs = await loop.run_in_executor(self._executor, self._refill_sync)
            self._buffer.extend(pairs)
            if not self._buffer:
                self._done = True
                return None

        fixed_frame, ppo_frame = self._buffer.popleft()
        self.current_t = fixed_frame["t"]
        is_last = self._episode_ended and not self._buffer
        if is_last:
            self._done = True

        return {
            "type": "frame",
            "seed": self.seed,
            "t": self.current_t,
            "max_seconds": MAX_SECONDS,
            "done": is_last,
            "fixed": fixed_frame,
            "ppo": ppo_frame,
        }

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(self._executor, self._close_sync)
        finally:
            self._executor.shutdown(wait=True)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Pre-parse the SUMO road network so /api/network responds immediately.
    load_network_geometry()
    try:
        yield
    finally:
        for runner in list(_active_runners):
            await runner.close()
        _active_runners.clear()


app = FastAPI(title="EcoTwin Live Dashboard", lifespan=lifespan)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(FRONTEND_FILE)


@app.get("/api/health")
async def health() -> JSONResponse:
    return JSONResponse({"status": "ok"})


@app.get("/api/network")
async def network() -> JSONResponse:
    return JSONResponse(load_network_geometry())


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    runner = DualSimRunner(seed=DEFAULT_SEED)
    _active_runners.add(runner)

    running = True
    speed = 1
    seed = DEFAULT_SEED
    recv_task: asyncio.Task[str] | None = None

    async def send_status() -> None:
        await ws.send_json(
            {
                "type": "status",
                "running": running,
                "speed": speed,
                "seed": seed,
                "t": runner.current_t,
                "done": runner.done,
            }
        )

    async def handle_command(raw_text: str) -> None:
        nonlocal running, speed, seed
        try:
            msg = json.loads(raw_text)
        except json.JSONDecodeError:
            await ws.send_json({"type": "error", "message": "Invalid JSON command."})
            return

        cmd = msg.get("type")
        if cmd == "start":
            if runner.done:
                init_frame = await runner.reset(seed)
                await ws.send_json({"type": "init", "running": True, "speed": speed, **init_frame})
            running = True
            await send_status()
        elif cmd == "pause":
            running = False
            await send_status()
        elif cmd == "speed":
            req_speed = msg.get("speed")
            if req_speed in ALLOWED_SPEEDS:
                speed = int(req_speed)
                await send_status()
            else:
                await ws.send_json({"type": "error", "message": f"Unsupported speed: {req_speed}"})
        elif cmd == "restart":
            req_seed = msg.get("seed", seed)
            if req_seed not in ALLOWED_SEEDS:
                await ws.send_json({"type": "error", "message": f"Unsupported seed: {req_seed}"})
                return
            seed = int(req_seed)
            auto_start = bool(msg.get("auto_start", True))
            init_frame = await runner.reset(seed)
            running = auto_start
            await ws.send_json({"type": "init", "running": running, "speed": speed, **init_frame})
        elif cmd == "seed":
            req_seed = msg.get("seed")
            if req_seed not in ALLOWED_SEEDS:
                await ws.send_json({"type": "error", "message": f"Unsupported seed: {req_seed}"})
                return
            seed = int(req_seed)
            init_frame = await runner.reset(seed)
            await ws.send_json({"type": "init", "running": running, "speed": speed, **init_frame})

    try:
        init_frame = await runner.reset(seed)
        await ws.send_json({"type": "init", "running": running, "speed": speed, **init_frame})

        recv_task = asyncio.create_task(ws.receive_text())
        while True:
            if running and not runner.done:
                frame = await runner.next_frame()
                if frame is not None:
                    await ws.send_json(frame)
                    if frame["done"]:
                        running = False
                        await ws.send_json(
                            {
                                "type": "done",
                                "seed": seed,
                                "t": frame["t"],
                                "fixed": frame["fixed"],
                                "ppo": frame["ppo"],
                            }
                        )
                        continue

                # Wait 1/speed seconds, waking immediately if a command arrives.
                done_tasks, _ = await asyncio.wait(
                    {recv_task},
                    timeout=1.0 / speed,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if recv_task in done_tasks:
                    raw_text = recv_task.result()
                    recv_task = asyncio.create_task(ws.receive_text())
                    await handle_command(raw_text)
            else:
                raw_text = await recv_task
                recv_task = asyncio.create_task(ws.receive_text())
                await handle_command(raw_text)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await ws.send_json({"type": "error", "message": str(exc)})
        except Exception:
            pass
    finally:
        if recv_task is not None and not recv_task.done():
            recv_task.cancel()
            try:
                await recv_task
            except (asyncio.CancelledError, WebSocketDisconnect, Exception):
                pass
        _active_runners.discard(runner)
        await runner.close()
