"""A whole fleet in one process: control plane plus edge agents, connected by the in-memory broker.

Nothing runs in the background. ``fleet.step()`` moves a fake clock, feeds each agent's sensor replay,
sends heartbeats and buffered predictions, delivers MQTT messages and ticks the control plane.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from fleetops.bus import MemoryBroker, MemoryBus
from fleetops.config import ControlSettings, EdgeSettings
from fleetops.controlplane import create_app
from fleetops.edge import EdgeAgent, offline_will
from fleetops.messages import device_secret
from fleetops.training import TrainingResult, TrainParams, train_model

MASTER, API_KEY, MODEL = "test-master-key", "test-api-key", "anomaly-detector"
DEVICES = ("edge-01", "edge-02", "edge-03")
FAST = {"observation_seconds": 0, "min_inferences": 10, "ack_timeout_seconds": 30, "health_timeout_seconds": 60}
FINAL = ("COMPLETED", "ROLLED_BACK", "FAILED")


@pytest.fixture(scope="session")
def models() -> dict[int, tuple[TrainParams, TrainingResult]]:
    """v1 and v2 exactly as the demo trains them (default settings, seeds 1 and 2)."""
    params = {1: TrainParams(seed=1), 2: TrainParams(seed=2)}
    return {v: (p, train_model(p)) for v, p in params.items()}


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 1, 1, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now


class Fleet:
    def __init__(self, tmp: Path, models: dict[int, tuple[TrainParams, TrainingResult]]) -> None:
        self.tmp, self.broker, self.clock = tmp, MemoryBroker(), Clock()
        settings = ControlSettings(
            api_key=API_KEY,
            device_key_master=MASTER,
            database_url=f"sqlite:///{tmp}/cp.db",
            artifact_dir=tmp / "artifacts",
            simulation=True,
            retry_seconds=5,
            max_attempts=3,
            _env_file=None,  # type: ignore[call-arg]
        )
        self.app = create_app(settings, bus=MemoryBus(self.broker), background=False)
        self.client = TestClient(self.app, headers={"Authorization": f"Bearer {API_KEY}"})
        self.client.__enter__()  # runs the lifespan: subscribes the control plane
        self.cp = self.app.state.cp
        self.cp.engine.clock = self.clock
        for _, (params, result) in sorted(models.items()):
            self.cp.register(MODEL, params, result, "test")
        self.agents: dict[str, EdgeAgent] = {}
        for device_id in DEVICES:
            self.client.post("/api/v1/devices", json={"device_id": device_id, "group": "line-a"})
            self.add_agent(device_id)

    def add_agent(self, device_id: str, **settings: Any) -> EdgeAgent:
        s = EdgeSettings(
            device_id=device_id,
            device_secret=device_secret(MASTER, device_id),
            data_dir=self.tmp / device_id,
            sensor_seed=int(device_id[-1]),
            label_fraction=1.0,
            simulation=True,
            **settings,
        )
        agent = EdgeAgent(s, MemoryBus(self.broker, will=offline_will(device_id)), http=self.client)
        agent.start(loops=False)
        agent.announce()
        self.agents[device_id] = agent
        return agent

    def step(self, seconds: float = 1.0, samples: int = 5) -> None:
        self.clock.now += timedelta(seconds=seconds)
        for agent in self.agents.values():
            for _ in range(samples):
                agent.sensor_step()
            agent.send_heartbeat()
            agent.flush()
        self.broker.pump()
        self.cp.tick()
        self.broker.pump()

    def run_until(self, done: Callable[[], bool], max_steps: int = 100) -> None:
        for _ in range(max_steps):
            if done():
                return
            self.step()
        raise AssertionError("condition not reached")

    def deploy(self, version: int, **body: Any) -> str:
        r = self.client.post(
            "/api/v1/deployments",
            json={"model_name": MODEL, "model_version": version, "group": "line-a", "health": FAST, **body},
        )
        assert r.status_code == 201, r.text
        return str(r.json()["id"])

    def deployment(self, dep_id: str) -> dict[str, Any]:
        return dict(self.client.get(f"/api/v1/deployments/{dep_id}").json())

    def finish(self, dep_id: str) -> dict[str, Any]:
        self.run_until(lambda: self.deployment(dep_id)["state"] in FINAL)
        return self.deployment(dep_id)

    def active(self, device_id: str) -> int | None:
        ref = self.agents[device_id].store.state.active
        return ref.version if ref else None

    def faults(self, device_id: str, **faults: list[int]) -> None:
        assert self.client.post(f"/api/v1/devices/{device_id}/faults", json=faults).status_code == 200
        self.broker.pump()


@pytest.fixture
def fleet(tmp_path: Path, models: dict[int, tuple[TrainParams, TrainingResult]]) -> Iterator[Fleet]:
    f = Fleet(tmp_path, models)
    yield f
    f.client.__exit__(None, None, None)


@pytest.fixture
def fleet_on_v1(fleet: Fleet) -> Fleet:
    """All three devices healthy on v1."""
    assert fleet.finish(fleet.deploy(1))["state"] == "COMPLETED"
    return fleet
