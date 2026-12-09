"""Control plane: management API, MQTT ingest, model training and registry, drift checks, background ticker.

python -m fleetops.controlplane      # settings from FLEETOPS_* (see config.py)
"""

from __future__ import annotations

import hmac
import logging
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest
from pydantic import Field
from sqlalchemy import func, select

from fleetops.bus import MqttBus
from fleetops.config import ControlSettings
from fleetops.db import (
    Deployment,
    Device,
    DriftReport,
    Event,
    ModelVersion,
    Sample,
    log_event,
    make_sessions,
    transaction,
)
from fleetops.drift import evaluate_drift, labelled_quality
from fleetops.engine import DeploymentSpec, EngineError, GateRejected, RolloutEngine, deployment_view
from fleetops.messages import (
    DEVICE_ID,
    NAME,
    ROOT,
    Command,
    Faults,
    Heartbeat,
    PredictionBatch,
    Status,
    Strict,
    device_secret,
    topic,
)
from fleetops.modelfile import load_bundle, save_bundle, sha256_file
from fleetops.training import TrainingResult, TrainParams, train_model

logger = logging.getLogger(__name__)
DEVICES_ONLINE = Gauge("fleetops_devices_online", "Devices with a recent heartbeat")
SAMPLES = Counter("fleetops_prediction_samples", "Prediction samples received from devices")
DRIFT_PSI = Gauge("fleetops_drift_psi", "Latest PSI per device and feature", ["device", "model", "feature"])


class ControlPlane:
    def __init__(self, settings: ControlSettings, bus: Any) -> None:
        self.s, self.bus = settings, bus
        self.master = settings.device_key_master.get_secret_value()
        settings.artifact_dir.mkdir(parents=True, exist_ok=True)
        if settings.database_url.startswith("sqlite:///"):
            Path(settings.database_url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        self.sessions = make_sessions(settings.database_url)
        self.engine = RolloutEngine(
            self.sessions,
            self._publish_command,
            self.master,
            retry_seconds=settings.retry_seconds,
            max_attempts=settings.max_attempts,
        )
        self._register_lock = threading.Lock()
        self._last_drift = time.monotonic()
        self._stop = threading.Event()

    def start(self) -> None:
        self.bus.subscribe(f"{ROOT}/+/heartbeat", self.on_heartbeat)
        self.bus.subscribe(f"{ROOT}/+/status", self.on_status)
        self.bus.subscribe(f"{ROOT}/+/predictions", self.on_predictions)
        self.bus.start()

    def stop(self) -> None:
        self._stop.set()
        self.bus.stop()

    def run_ticker(self) -> None:
        while not self._stop.wait(1.0):
            try:
                self.tick()
            except Exception:
                logger.exception("tick failed")

    def tick(self) -> None:
        """Move rollouts on (timeouts, resends), notice silent devices, check drift now and then."""
        self.engine.advance_all()
        cutoff = self.engine.clock() - timedelta(seconds=self.s.offline_after_seconds)
        with transaction(self.sessions) as db:
            for d in db.scalars(select(Device).where(Device.online, Device.last_seen < cutoff)):
                d.online = False
                log_event(db, "system", "device.offline", "no heartbeat", device_id=d.device_id)
            DEVICES_ONLINE.set(db.scalar(select(func.count()).select_from(Device).where(Device.online)) or 0)
        if time.monotonic() - self._last_drift >= self.s.drift_every_seconds:
            self._last_drift = time.monotonic()
            self.run_drift()

    # ---------------------------------------------------------------- MQTT ingest
    # The device id in the topic is tied to the device's broker login by the ACL, so it must match the payload.

    def _publish_command(self, cmd: Command) -> None:
        self.bus.publish(topic(cmd.device_id, "commands"), cmd.model_dump_json().encode())

    def on_heartbeat(self, t: str, payload: bytes) -> None:
        hb = Heartbeat.model_validate_json(payload)
        if t.split("/")[2] == hb.device_id:
            self.engine.on_heartbeat(hb)

    def on_status(self, t: str, payload: bytes) -> None:
        msg = Status.model_validate_json(payload)
        if t.split("/")[2] != msg.device_id:
            return
        if msg.kind == "ack":
            self.engine.on_ack(msg)
            return
        with transaction(self.sessions) as db:
            device = db.get(Device, msg.device_id)
            if device and device.online != (msg.kind == "online"):
                device.online = msg.kind == "online"
                device.last_seen = self.engine.clock() if device.online else device.last_seen
                log_event(db, f"device:{msg.device_id}", f"device.{msg.kind}", device_id=msg.device_id)

    def on_predictions(self, t: str, payload: bytes) -> None:
        batch = PredictionBatch.model_validate_json(payload)
        if t.split("/")[2] != batch.device_id:
            return
        with transaction(self.sessions) as db:
            if db.get(Device, batch.device_id) is None:
                return
            db.add_all(
                Sample(
                    device_id=batch.device_id,
                    model_name=p.model_name,
                    model_version=p.model_version,
                    ts=p.ts,
                    features=p.features,
                    anomaly=p.anomaly,
                    label=p.label,
                )
                for p in batch.samples
            )
        SAMPLES.inc(len(batch.samples))

    # ---------------------------------------------------------------- models and drift

    def train_and_register(self, name: str, params: TrainParams, actor: str) -> ModelVersion:
        return self.register(name, params, train_model(params), actor)

    def register(self, name: str, params: TrainParams, result: TrainingResult, actor: str) -> ModelVersion:
        with self._register_lock, transaction(self.sessions) as db:
            latest = db.scalar(select(func.max(ModelVersion.version)).where(ModelVersion.name == name))
            version = (latest or 0) + 1
            path = self.s.artifact_dir / name / f"{version}.safetensors"
            path.parent.mkdir(parents=True, exist_ok=True)
            save_bundle(path, result.tensors, result.meta)
            load_bundle(path)  # never register a bundle we cannot load ourselves
            mv = ModelVersion(
                name=name,
                version=version,
                sha256=sha256_file(path),
                size_bytes=path.stat().st_size,
                params=params.model_dump(),
                metrics=result.metrics,
                evaluation=result.evaluation,
                reference=result.reference,
                features=result.meta.features,
            )
            db.add(mv)
            log_event(db, actor, "model.registered", f"{name}:{version} bench_f1={result.metrics['bench_f1']:.3f}")
        return mv

    def run_drift(self) -> list[dict[str, Any]]:
        """Compare each device's recent inputs with the training data of the model it ran them on."""
        reports = []
        with transaction(self.sessions) as db:
            groups = db.execute(select(Sample.device_id, Sample.model_name, Sample.model_version).distinct()).all()
            for device_id, name, version in groups:
                mv = db.scalar(select(ModelVersion).where(ModelVersion.name == name, ModelVersion.version == version))
                if mv is None:
                    continue
                rows = list(
                    db.scalars(
                        select(Sample)
                        .where(
                            Sample.device_id == device_id, Sample.model_name == name, Sample.model_version == version
                        )
                        .order_by(Sample.id.desc())
                        .limit(self.s.drift_window)
                    )
                )
                x = np.array([r.features for r in rows], dtype=np.float64)
                status, features = evaluate_drift(mv.reference, mv.features, x, self.s.drift_min_samples)
                quality = labelled_quality([r.anomaly for r in rows], [r.label for r in rows])
                db.add(
                    DriftReport(
                        device_id=device_id,
                        model_name=name,
                        model_version=version,
                        status=status,
                        sample_count=len(rows),
                        features=features,
                        quality=quality,
                    )
                )
                for f in features:
                    DRIFT_PSI.labels(device_id, f"{name}:{version}", f["feature"]).set(f["psi"])
                if status == "ALERT":
                    flagged = ", ".join(f["feature"] for f in features if f["status"] == "ALERT")
                    note = f"{name}:{version} inputs drifted on {flagged}; review retraining (nothing automatic)"
                    log_event(db, "system", "drift.alert", note, device_id=device_id)
                reports.append(
                    {"device_id": device_id, "model": f"{name}:{version}", "status": status, "samples": len(rows)}
                    | {"features": features, "quality": quality}
                )
        return reports


# -------------------------------------------------------------------- HTTP API


class DeviceIn(Strict):
    device_id: str = Field(pattern=DEVICE_ID)
    group: str = Field(pattern=NAME)


class TrainIn(Strict):
    model_name: str = Field(pattern=NAME)
    params: TrainParams = Field(default_factory=TrainParams)


class RollbackIn(Strict):
    reason: str = Field(default="manual rollback", max_length=500)


def _same(a: str | None, b: str) -> bool:
    return a is not None and hmac.compare_digest(a.encode(), b.encode())


def operator(request: Request, authorization: Annotated[str | None, Header()] = None) -> str:
    """Bearer API key for the management endpoints; returns the actor name for the audit trail."""
    if not _same(authorization, f"Bearer {request.app.state.cp.s.api_key.get_secret_value()}"):
        raise HTTPException(401, "invalid or missing API key")
    return "operator"


Op = Annotated[str, Depends(operator)]


def create_app(settings: ControlSettings | None = None, bus: Any = None, background: bool = True) -> FastAPI:
    s = settings or ControlSettings()  # type: ignore[call-arg]
    if bus is None:
        password = s.mqtt_password.get_secret_value()
        bus = MqttBus(s.mqtt_host, s.mqtt_port, "fleetops-control-plane", s.mqtt_username, password)
    cp = ControlPlane(s, bus)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        cp.start()
        if background:
            threading.Thread(target=cp.run_ticker, daemon=True).start()
        yield
        cp.stop()

    app = FastAPI(title="FleetOps control plane", lifespan=lifespan)
    app.state.cp = cp

    @app.exception_handler(EngineError)
    async def engine_error(_request: Request, exc: EngineError) -> JSONResponse:
        body: dict[str, Any] = {"detail": str(exc)}
        if isinstance(exc, GateRejected):
            body["quality"] = exc.report.model_dump()
        return JSONResponse(body, status_code=exc.status_code)

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"status": "ok", "mqtt_connected": cp.bus.connected}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/api/v1/devices", status_code=201)
    def register_device(body: DeviceIn, actor: Op) -> dict[str, str]:
        with transaction(cp.sessions) as db:
            if db.get(Device, body.device_id) is None:
                db.add(Device(device_id=body.device_id, group=body.group))
                log_event(db, actor, "device.registered", f"group {body.group}", device_id=body.device_id)
        return {"device_id": body.device_id, "group": body.group}

    @app.get("/api/v1/devices")
    def list_devices(_: Op) -> list[dict[str, Any]]:
        with cp.sessions() as db:
            return [
                {
                    "device_id": d.device_id,
                    "group": d.group,
                    "online": d.online,
                    "last_seen": d.last_seen,
                    "active": (d.state or {}).get("active"),
                }
                for d in db.scalars(select(Device).order_by(Device.device_id))
            ]

    @app.post("/api/v1/devices/{device_id}/faults")
    def set_faults(device_id: str, body: Faults, actor: Op) -> dict[str, str]:
        if not s.simulation:
            raise HTTPException(404, "fault injection is disabled")
        cp.engine.send_faults(device_id, body, actor)
        return {"status": "sent"}

    @app.post("/api/v1/models/train", status_code=201)
    def train(body: TrainIn, actor: Op) -> dict[str, Any]:
        mv = cp.train_and_register(body.model_name, body.params, actor)
        return _version_view(mv)

    @app.get("/api/v1/models/{name}/versions")
    def list_versions(name: str, _: Op) -> list[dict[str, Any]]:
        with cp.sessions() as db:
            rows = db.scalars(select(ModelVersion).where(ModelVersion.name == name).order_by(ModelVersion.version))
            return [_version_view(mv) for mv in rows]

    @app.get("/api/v1/device/artifacts/{name}/{version}")
    def download(
        name: str,
        version: int,
        x_device_id: Annotated[str, Header()],
        authorization: Annotated[str | None, Header()] = None,
    ) -> FileResponse:
        if not _same(authorization, f"Bearer {device_secret(cp.master, x_device_id)}"):
            raise HTTPException(401, "invalid device credentials")
        with cp.sessions() as db:
            if db.get(Device, x_device_id) is None:
                raise HTTPException(403, "unknown device")
            mv = db.scalar(select(ModelVersion).where(ModelVersion.name == name, ModelVersion.version == version))
            if mv is None:
                raise HTTPException(404, "no such model version")
        return FileResponse(
            s.artifact_dir / mv.name / f"{mv.version}.safetensors", media_type="application/octet-stream"
        )

    @app.post("/api/v1/deployments", status_code=201)
    def create_deployment(body: DeploymentSpec, actor: Op) -> dict[str, Any]:
        dep_id = cp.engine.create(body, actor)
        return get_deployment(dep_id, actor)

    @app.get("/api/v1/deployments")
    def list_deployments(_: Op) -> list[dict[str, Any]]:
        with cp.sessions() as db:
            rows = db.scalars(select(Deployment).order_by(Deployment.created_at.desc()).limit(50))
            return [deployment_view(db, d) for d in rows]

    @app.get("/api/v1/deployments/{deployment_id}")
    def get_deployment(deployment_id: str, _: Op) -> dict[str, Any]:
        with cp.sessions() as db:
            dep = db.get(Deployment, deployment_id)
            if dep is None:
                raise HTTPException(404, "deployment not found")
            return deployment_view(db, dep)

    @app.post("/api/v1/deployments/{deployment_id}/rollback")
    def rollback(deployment_id: str, body: RollbackIn, actor: Op) -> dict[str, Any]:
        cp.engine.rollback(deployment_id, actor, body.reason)
        return get_deployment(deployment_id, actor)

    @app.post("/api/v1/drift/run")
    def run_drift(_: Op) -> list[dict[str, Any]]:
        return cp.run_drift()

    @app.get("/api/v1/events")
    def list_events(_: Op, deployment_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with cp.sessions() as db:
            query = select(Event).order_by(Event.id.desc()).limit(min(limit, 1000))
            if deployment_id:
                query = query.where(Event.deployment_id == deployment_id)
            return [
                {"at": e.at, "actor": e.actor, "action": e.action, "device_id": e.device_id, "detail": e.detail}
                for e in reversed(list(db.scalars(query)))
            ]

    return app


def _version_view(mv: ModelVersion) -> dict[str, Any]:
    return {
        "name": mv.name,
        "version": mv.version,
        "sha256": mv.sha256,
        "metrics": mv.metrics,
        "evaluation": mv.evaluation,
        "params": mv.params,
        "created_at": mv.created_at,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    uvicorn.run(create_app(), host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
