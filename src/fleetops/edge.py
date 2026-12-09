"""Edge agent: runs the model locally and follows signed commands from the control plane over MQTT.

Inference never needs the network. When the connection drops, the agent keeps predicting and buffers the
results until it is back. A model is only staged after its checksum and a test prediction pass, and the
state file is replaced atomically, so a restart always comes back on a model that worked.

    python -m fleetops.edge      # settings from FLEETOPS_EDGE_* (see config.py)
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field, ValidationError

from fleetops.bus import Disconnected, MqttBus, Will
from fleetops.config import EdgeSettings
from fleetops.hydraulic import stream_pool
from fleetops.messages import (
    Command,
    CommandType,
    Faults,
    Heartbeat,
    ModelRef,
    ModelState,
    ModelStats,
    Outcome,
    Prediction,
    PredictionBatch,
    Status,
    Strict,
    topic,
    utcnow,
)
from fleetops.modelfile import BundleError, InputRejected, MlpModel, load_bundle, sha256_file

logger = logging.getLogger(__name__)
INFERENCES = Counter("fleetops_edge_inferences", "Local inferences", ["device", "version", "result"])
LATENCY = Histogram("fleetops_edge_inference_seconds", "Local inference latency", ["device"])
BUFFERED = Gauge("fleetops_edge_buffered_predictions", "Predictions waiting for the network", ["device"])
CONNECTED = Gauge("fleetops_edge_mqtt_connected", "1 while the MQTT connection is up", ["device"])


class NoModel(Exception):
    """No model is active yet."""


class CommandFailed(Exception):
    pass


class ModelStore:
    """Model files plus ``state.json`` (active, staged, previous) on the device's disk."""

    def __init__(self, root: Path) -> None:
        self.dir = root / "models"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_file = root / "state.json"
        self.state = ModelState()
        if self.state_file.exists():
            try:
                self.state = ModelState.model_validate_json(self.state_file.read_text())
            except ValueError as exc:  # unreadable: start without a model; the control plane can redeploy one
                logger.error("ignoring unreadable %s: %s", self.state_file, exc)

    def path(self, m: ModelRef) -> Path:
        return self.dir / f"{m.name}-{m.version}-{m.sha256[:12]}.safetensors"

    def save(self, **changes: Any) -> None:
        self.state = self.state.model_copy(update=changes)
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(self.state.model_dump_json())
        os.replace(tmp, self.state_file)  # atomic: the file is either the old state or the new one
        keep = {self.path(m).name for m in (self.state.active, self.state.staged, self.state.previous) if m}
        for f in self.dir.glob("*.safetensors"):
            if f.name not in keep:
                f.unlink()


class Inference:
    """The active model and its statistics since activation. Thread-safe."""

    def __init__(self, device_id: str) -> None:
        self.device_id = device_id
        self._lock = threading.Lock()
        self.model: MlpModel | None = None
        self.ref: ModelRef | None = None
        self.faults = Faults()
        self._reset()

    def _reset(self) -> None:
        self._count, self._errors, self._since = 0, 0, time.monotonic()
        self._latencies: deque[float] = deque(maxlen=500)

    def swap(self, model: MlpModel | None, ref: ModelRef | None) -> None:
        with self._lock:
            self.model, self.ref = model, ref
            self._reset()

    def predict(self, features: list[float]) -> tuple[float, bool, float, ModelRef]:
        with self._lock:
            model, ref, faults = self.model, self.ref, self.faults
        if model is None or ref is None:
            raise NoModel("no active model")
        start = time.perf_counter()
        try:
            if ref.version in faults.fail_inference:
                raise RuntimeError(f"injected inference failure for version {ref.version}")
            score, anomaly = model.predict(features)
        except InputRejected:
            raise  # bad input is not a model failure
        except Exception:
            self._record(ref, time.perf_counter() - start, ok=False)
            raise
        seconds = time.perf_counter() - start
        self._record(ref, seconds, ok=True)
        return score, anomaly, seconds * 1000, ref

    def _record(self, ref: ModelRef, seconds: float, ok: bool) -> None:
        with self._lock:
            if ref != self.ref:  # the model was swapped mid-call: keep the new statistics clean
                return
            self._count += 1
            self._errors += 0 if ok else 1
            self._latencies.append(seconds * 1000)
        INFERENCES.labels(self.device_id, str(ref.version), "ok" if ok else "error").inc()
        LATENCY.labels(self.device_id).observe(seconds)

    def stats(self) -> ModelStats | None:
        with self._lock:
            if self.ref is None:
                return None
            return ModelStats(
                name=self.ref.name,
                version=self.ref.version,
                inference_count=self._count,
                inference_errors=self._errors,
                latency_p95_ms=float(np.percentile(self._latencies, 95)) if self._latencies else 0.0,
                active_seconds=time.monotonic() - self._since,
            )


class SensorReplay:
    """Replays recorded rig cycles in a seeded order per device (stand-in for a PLC feed)."""

    def __init__(self, seed: int, scenario: str, label_fraction: float) -> None:
        self._x, self._y = stream_pool(scenario)
        self._label_fraction = label_fraction
        self._order_rng = np.random.default_rng(seed)
        self._rng = np.random.default_rng(seed + 10_000)
        self._order = self._order_rng.permutation(len(self._x))
        self._cursor = 0

    def next(self) -> tuple[list[float], bool | None]:
        if self._cursor >= len(self._order):
            self._order, self._cursor = self._order_rng.permutation(len(self._x)), 0
        i = int(self._order[self._cursor])
        self._cursor += 1
        reveal = self._rng.random() < self._label_fraction
        return [float(v) for v in self._x[i]], (bool(self._y[i]) if reveal else None)


def offline_will(device_id: str) -> Will:
    status = Status(kind="offline", device_id=device_id, sent_at=utcnow())
    return Will(topic(device_id, "status"), status.model_dump_json().encode())


class EdgeAgent:
    def __init__(self, settings: EdgeSettings, bus: Any, http: httpx.Client | None = None) -> None:
        self.s, self.bus = settings, bus
        self.device_id = settings.device_id
        self._secret = settings.device_secret.get_secret_value()
        self.store = ModelStore(settings.data_dir)
        self.inference = Inference(self.device_id)
        self.http = http or httpx.Client(base_url=settings.control_plane_url, timeout=30)
        self.buffer: deque[Prediction] = deque(maxlen=20_000)  # results waiting for the network
        self._answers: dict[str, Status] = {}  # recent acks: a resent command is answered again, not re-run
        self._sensor = SensorReplay(settings.sensor_seed, settings.scenario, settings.label_fraction)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._recover()

    def _recover(self) -> None:
        active = self.store.state.active
        if active is None:
            return
        path = self.store.path(active)
        try:
            if sha256_file(path) != active.sha256:
                raise BundleError("checksum mismatch")
            self.inference.swap(load_bundle(path), active)
        except (BundleError, OSError) as exc:
            logger.error("active model %s unusable after restart (%s); running without a model", active, exc)
            self.store.save(active=None)

    # ---------------------------------------------------------------- loops

    def start(self, loops: bool = True) -> None:
        self.bus.subscribe(topic(self.device_id, "commands"), self.on_command)
        self.bus.start()
        if not loops:
            return
        for fn, period in (
            (self.sensor_step, 1 / self.s.sensor_hz),
            (self.send_heartbeat, self.s.heartbeat_seconds),
            (self.flush, self.s.flush_seconds),
        ):
            threading.Thread(target=self._loop, args=(fn, period), daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        self.bus.stop()

    def _loop(self, fn: Callable[[], Any], period: float) -> None:
        while not self._stop.wait(period):
            try:
                fn()
            except Exception:
                logger.exception("%s failed", fn.__name__)

    def announce(self) -> None:
        """On every (re)connect: say we are online, report state, send what was buffered."""
        self._publish("status", Status(kind="online", device_id=self.device_id, sent_at=utcnow()))
        self.send_heartbeat()
        self.flush()

    def sensor_step(self) -> None:
        features, label = self._sensor.next()
        try:
            score, anomaly, _, ref = self.inference.predict(features)
        except Exception:  # no model, rejected input or a failed inference (already counted)
            return
        self.buffer.append(
            Prediction(
                ts=utcnow(),
                model_name=ref.name,
                model_version=ref.version,
                features=features,
                score=score,
                anomaly=anomaly,
                label=label,
            )
        )
        BUFFERED.labels(self.device_id).set(len(self.buffer))

    def send_heartbeat(self) -> bool:
        CONNECTED.labels(self.device_id).set(1 if self.bus.connected else 0)
        hb = Heartbeat(
            device_id=self.device_id,
            sent_at=utcnow(),
            state=self.store.state,
            stats=self.inference.stats(),
            buffered_predictions=len(self.buffer),
        )
        return self._publish("heartbeat", hb)

    def flush(self, max_batch: int = 500) -> int:
        sent = 0
        while self.buffer and self.bus.connected:
            batch = [self.buffer.popleft() for _ in range(min(max_batch, len(self.buffer)))]
            if not self._publish("predictions", PredictionBatch(device_id=self.device_id, samples=batch)):
                self.buffer.extendleft(reversed(batch))
                break
            sent += len(batch)
        BUFFERED.labels(self.device_id).set(len(self.buffer))
        return sent

    def set_network(self, enabled: bool) -> None:
        """Simulated outage: MQTT goes away, local inference carries on."""
        if enabled:
            self.bus.restore_network()
        else:
            self.bus.drop_network()

    def _publish(self, channel: str, msg: BaseModel) -> bool:
        try:
            self.bus.publish(topic(self.device_id, channel), msg.model_dump_json().encode(), retain=channel == "status")
            return True
        except Disconnected:
            return False

    # ---------------------------------------------------------------- commands

    def on_command(self, _topic: str, payload: bytes) -> None:
        try:
            cmd = Command.model_validate_json(payload)
        except ValidationError as exc:
            logger.warning("dropping malformed command: %s", exc)
            return
        self._publish("status", self.handle(cmd))

    def handle(self, cmd: Command) -> Status:
        with self._lock:
            if cmd.device_id != self.device_id or not cmd.verify(self._secret):
                return self._ack(cmd, Outcome.REJECTED, "bad signature")
            if cmd.command_id in self._answers:
                return self._answers[cmd.command_id]
            if cmd.generation <= self.store.state.last_generation:
                return self._ack(cmd, Outcome.REJECTED, f"stale command (generation {cmd.generation})")
            try:
                outcome, detail = self._execute(cmd)
            except CommandFailed as exc:
                outcome, detail = Outcome.FAILED, str(exc)
            self.store.save(last_generation=cmd.generation)
            ack = self._ack(cmd, outcome, detail)
            self._answers[cmd.command_id] = ack
            while len(self._answers) > 100:
                self._answers.pop(next(iter(self._answers)))
            logger.info("%s -> %s: %s", cmd.type, outcome, detail)
            return ack

    def _ack(self, cmd: Command, outcome: Outcome, detail: str) -> Status:
        return Status(
            kind="ack",
            device_id=self.device_id,
            sent_at=utcnow(),
            command_id=cmd.command_id,
            command_type=cmd.type,
            deployment_id=cmd.deployment_id,
            outcome=outcome,
            detail=detail,
        )

    def _execute(self, cmd: Command) -> tuple[Outcome, str]:
        state, m = self.store.state, cmd.model
        if cmd.type == CommandType.DEPLOY and m and cmd.artifact_path:
            if state.staged != m:
                self._download(m, cmd.artifact_path)
                self.store.save(staged=m)
            return Outcome.STAGED, f"{m} verified and staged"
        if cmd.type == CommandType.ACTIVATE and m:
            if state.staged != m:
                raise CommandFailed(f"{m} is not staged")
            model = self._load(m)
            self.store.save(previous=state.active, active=m, staged=None)
            self.inference.swap(model, m)
            return Outcome.ACTIVE, f"now serving {m}"
        if cmd.type == CommandType.ROLLBACK:
            target = cmd.rollback_to
            model = self._load(target) if target else None
            self.store.save(active=target, staged=None, previous=None)
            self.inference.swap(model, target)
            return Outcome.ROLLED_BACK, f"back on {target or 'no model'}"
        if cmd.type == CommandType.ABORT:
            if m and state.staged == m:
                self.store.save(staged=None)
            return Outcome.ABORTED, f"dropped staged {m}"
        if cmd.type == CommandType.SET_FAULTS:
            if not self.s.simulation:
                raise CommandFailed("fault injection is disabled on this device")
            self.inference.faults = cmd.faults or Faults()
            return Outcome.ACCEPTED, f"faults set: {self.inference.faults.model_dump()}"
        raise CommandFailed(f"incomplete {cmd.type} command")

    def _load(self, m: ModelRef) -> MlpModel:
        try:
            return load_bundle(self.store.path(m))
        except BundleError as exc:
            raise CommandFailed(f"cannot load {m}: {exc}") from exc

    def _download(self, m: ModelRef, path: str) -> None:
        dest = self.store.path(m)
        part = dest.with_suffix(".part")
        try:
            headers = {"Authorization": f"Bearer {self._secret}", "X-Device-ID": self.device_id}
            with self.http.stream("GET", path, headers=headers) as r:
                r.raise_for_status()
                with part.open("wb") as fh:
                    for chunk in r.iter_bytes():
                        fh.write(chunk)
            if m.version in self.inference.faults.corrupt_download:  # simulation: flip one byte
                data = bytearray(part.read_bytes())
                data[len(data) // 2] ^= 0xFF
                part.write_bytes(data)
            if sha256_file(part) != m.sha256:
                raise CommandFailed("checksum mismatch: download rejected")
            model = load_bundle(part)
            midpoint = [(lo + hi) / 2 for lo, hi in zip(model.meta.feature_min, model.meta.feature_max, strict=True)]
            model.predict(midpoint)  # it must load and answer before it can be staged
            os.replace(part, dest)
        except httpx.HTTPError as exc:
            raise CommandFailed(f"download failed: {exc}") from exc
        except (BundleError, InputRejected) as exc:
            raise CommandFailed(f"model failed its load check: {exc}") from exc
        finally:
            part.unlink(missing_ok=True)


class PredictIn(Strict):
    features: list[float] = Field(max_length=64)


class NetworkIn(Strict):
    enabled: bool


def create_edge_app(agent: EdgeAgent) -> FastAPI:
    app = FastAPI(title=f"FleetOps edge agent {agent.device_id}")

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {
            "device_id": agent.device_id,
            "active": agent.store.state.active,
            "mqtt_connected": agent.bus.connected,
            "buffered_predictions": len(agent.buffer),
            "stats": agent.inference.stats(),
        }

    @app.post("/predict")
    def predict(body: PredictIn) -> dict[str, Any]:
        try:
            score, anomaly, ms, ref = agent.inference.predict(body.features)
        except NoModel as exc:
            raise HTTPException(503, str(exc)) from exc
        except InputRejected as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(500, "inference failed") from exc
        return {"score": score, "anomaly": anomaly, "latency_ms": ms, "model": str(ref)}

    @app.post("/network")
    def network(body: NetworkIn) -> dict[str, bool]:
        if not agent.s.simulation:
            raise HTTPException(404)
        agent.set_network(body.enabled)
        return {"enabled": body.enabled}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    s = EdgeSettings()  # type: ignore[call-arg]
    holder: list[EdgeAgent] = []
    bus = MqttBus(
        s.mqtt_host,
        s.mqtt_port,
        f"fleetops-{s.device_id}",
        s.device_id,
        s.device_secret.get_secret_value(),
        will=offline_will(s.device_id),
        on_connect=lambda: holder[0].announce(),
    )
    agent = EdgeAgent(s, bus)
    holder.append(agent)
    agent.start()
    uvicorn.run(create_edge_app(agent), host="0.0.0.0", port=s.http_port, log_level="warning")
    agent.stop()


if __name__ == "__main__":
    main()
