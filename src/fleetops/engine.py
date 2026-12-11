"""Rollout engine: canary first, then batches, with automatic rollback.

All rollout state lives in the database, so ``advance`` can run at any time (the 1 s ticker, a device
acknowledgement, a control-plane restart) and continues from where the rollout stands. Commands are
collected during a transaction and published only after it commits; a lost message is healed by resending
it, and a lost acknowledgement by the device state in the next heartbeat.

Target:      PENDING -> DISTRIBUTING -> STAGED -> ACTIVE (verified once healthy); any step can end in FAILED.
             A rollback sends ROLLBACK (or ABORT if the model was never activated) -> ROLLED_BACK;
             devices that were never touched become CANCELLED.
Deployment:  IN_PROGRESS -> COMPLETED, or ROLLING_BACK -> ROLLED_BACK (FAILED if a device could not roll back).
"""

from __future__ import annotations

import logging
import math
import threading
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime
from typing import Any

from prometheus_client import Counter
from pydantic import Field
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from fleetops.db import Deployment, Device, ModelVersion, Target, log_event, transaction
from fleetops.messages import (
    Command,
    CommandType,
    Faults,
    HealthCriteria,
    Heartbeat,
    ModelRef,
    Outcome,
    RolloutStrategy,
    Status,
    Strict,
    device_secret,
    utcnow,
)
from fleetops.quality import Evidence, GateReport, QualityGate, evaluate_gate

logger = logging.getLogger(__name__)
COMMANDS = Counter("fleetops_commands", "Commands sent to devices", ["type"])
ROLLBACKS = Counter("fleetops_rollbacks", "Rollbacks started", ["trigger"])
FINISHED = Counter("fleetops_deployments_finished", "Deployments that reached a final state", ["state"])
# Start each label at 0. A series that first appears at 1 has no increase() in Prometheus,
# so the RolloutRolledBack alert would never fire for the first rollback.
for _trigger in ("automatic", "manual"):
    ROLLBACKS.labels(_trigger)
for _state in ("COMPLETED", "ROLLED_BACK", "FAILED"):
    FINISHED.labels(_state)

IN_FLIGHT = ("IN_PROGRESS", "ROLLING_BACK")
EARLY_FAIL_MIN_SAMPLES = 5  # below this many inferences, error rates are too noisy to fail on


class EngineError(Exception):
    status_code = 400


class NotFound(EngineError):
    status_code = 404


class Conflict(EngineError):
    status_code = 409


class GateRejected(EngineError):
    status_code = 422

    def __init__(self, report: GateReport) -> None:
        super().__init__("quality gate failed: " + "; ".join(report.failures))
        self.report = report


class DeploymentSpec(Strict):
    model_name: str
    model_version: int
    group: str
    strategy: RolloutStrategy = Field(default_factory=RolloutStrategy)
    health: HealthCriteria = Field(default_factory=HealthCriteria)
    quality_gate: QualityGate | None = None


def plan_batches(device_ids: Sequence[str], strategy: RolloutStrategy) -> list[list[str]]:
    """``[canary, *followers]``, ordered by device id so reruns and tests are reproducible."""
    ordered = sorted(device_ids)
    canary, rest = ordered[: strategy.canary_count], ordered[strategy.canary_count :]
    step = max(1, math.ceil(len(ordered) * strategy.batch_percent / 100))
    return [canary] + [rest[i : i + step] for i in range(0, len(rest), step)]


def check_health(c: HealthCriteria, stats: dict[str, Any] | None) -> tuple[str, str]:
    """PASS, FAIL or WAIT for a freshly activated model, judged from the device's own statistics."""
    if not stats:
        return "WAIT", "no statistics yet"
    count, errors, p95 = stats["inference_count"], stats["inference_errors"], stats["latency_p95_ms"]
    if count >= EARLY_FAIL_MIN_SAMPLES:
        if errors / count > c.max_error_rate:
            return "FAIL", f"inference error rate {errors / count:.0%} > {c.max_error_rate:.0%}"
        if p95 > c.max_p95_latency_ms:
            return "FAIL", f"p95 latency {p95:.1f} ms > {c.max_p95_latency_ms:.1f} ms"
    if stats["active_seconds"] >= c.observation_seconds and count >= c.min_inferences:
        return "PASS", f"{count} inferences, {errors} errors, p95 {p95:.2f} ms"
    return "WAIT", f"{count}/{c.min_inferences} inferences after {stats['active_seconds']:.0f} s"


def deployment_view(db: Session, dep: Deployment) -> dict[str, Any]:
    targets = db.scalars(select(Target).where(Target.deployment_id == dep.id).order_by(Target.batch, Target.device_id))
    return {
        "id": dep.id,
        "model": dep.model,
        "group": dep.group,
        "state": dep.state,
        "reason": dep.reason,
        "batch": f"{min(dep.current_batch + 1, dep.batch_count)}/{dep.batch_count}",
        "quality": dep.quality,
        "created_by": dep.created_by,
        "created_at": dep.created_at,
        "targets": [
            {"device_id": t.device_id, "batch": t.batch, "state": t.state, "verified": t.verified, "error": t.error}
            for t in targets
        ],
    }


class RolloutEngine:
    def __init__(
        self,
        sessions: sessionmaker[Session],
        publish: Callable[[Command], None],
        master_key: str,
        *,
        retry_seconds: float = 10.0,
        max_attempts: int = 4,
        clock: Callable[[], datetime] = utcnow,
    ) -> None:
        self._sessions, self._publish = sessions, publish
        self._master = master_key
        self._retry, self._max_attempts = retry_seconds, max_attempts
        self.clock = clock  # replaceable in tests
        self._lock = threading.RLock()  # one rollout step at a time; the fleet is small

    # ---------------------------------------------------------------- public API

    def create(self, spec: DeploymentSpec, actor: str) -> str:
        report: GateReport | None = None
        dep_id = uuid.uuid4().hex[:12]
        with self._step() as (db, _):
            mv = db.scalar(
                select(ModelVersion).where(
                    ModelVersion.name == spec.model_name, ModelVersion.version == spec.model_version
                )
            )
            if mv is None:
                raise NotFound(f"model {spec.model_name}:{spec.model_version} not found")
            busy = db.scalar(
                select(Deployment.id).where(Deployment.group == spec.group, Deployment.state.in_(IN_FLIGHT))
            )
            if busy:
                raise Conflict(f"group {spec.group} already has rollout {busy} in progress")
            devices = list(db.scalars(select(Device).where(Device.group == spec.group)))
            if not devices:
                raise EngineError(f"no devices in group {spec.group}")
            if spec.quality_gate:
                candidate = Evidence(mv.version, mv.metrics, mv.evaluation)
                report = evaluate_gate(spec.quality_gate, candidate, self._incumbents(db, devices, mv))
                if not report.passed:  # recorded, but no deployment and no device touched
                    log_event(db, actor, "deployment.blocked", "; ".join(report.failures))
            if report is None or report.passed:
                model = ModelRef(name=mv.name, version=mv.version, sha256=mv.sha256)
                batches = plan_batches([d.device_id for d in devices], spec.strategy)
                dep = Deployment(
                    id=dep_id,
                    model=model.model_dump(),
                    group=spec.group,
                    state="IN_PROGRESS",
                    strategy=spec.strategy.model_dump(),
                    health=spec.health.model_dump(),
                    batch_count=len(batches),
                    quality=report.model_dump() if report else None,
                    created_by=actor,
                )
                db.add(dep)
                for i, batch in enumerate(batches):
                    db.add_all(Target(deployment_id=dep.id, device_id=d, batch=i, state="PENDING") for d in batch)
                log_event(
                    db, actor, "deployment.created", f"{model} to {spec.group}, batches {batches}", deployment_id=dep.id
                )
        if report is not None and not report.passed:
            raise GateRejected(report)
        self.advance(dep_id)
        return dep_id

    def advance(self, deployment_id: str) -> None:
        with self._step() as (db, outbox):
            self._advance(db, self._get(db, deployment_id), outbox)

    def advance_all(self) -> None:
        with self._sessions() as db:
            ids = list(db.scalars(select(Deployment.id).where(Deployment.state.in_(IN_FLIGHT))))
        for dep_id in ids:
            try:
                self.advance(dep_id)
            except Exception:
                logger.exception("advancing %s failed", dep_id)

    def rollback(self, deployment_id: str, actor: str, reason: str = "manual rollback") -> None:
        with self._step() as (db, outbox):
            dep = self._get(db, deployment_id)
            if dep.state not in ("IN_PROGRESS", "COMPLETED"):
                raise Conflict(f"deployment is {dep.state}; cannot roll back")
            newer = db.scalar(
                select(Deployment.id).where(
                    Deployment.group == dep.group,
                    Deployment.created_at > dep.created_at,
                    Deployment.state != "ROLLED_BACK",
                )
            )
            if newer:
                raise Conflict(f"deployment {newer} is newer; roll that one back first")
            self._start_rollback(db, dep, actor, reason, "manual", outbox)
            self._advance(db, dep, outbox)

    def on_ack(self, msg: Status) -> None:
        if not msg.deployment_id:
            return
        with self._step() as (db, outbox):
            dep = db.get(Deployment, msg.deployment_id)
            t = self._target(db, dep.id, msg.device_id) if dep else None
            if dep is None or t is None or not t.pending or t.pending["command_id"] != msg.command_id:
                return  # unknown, duplicate or out-of-date acknowledgement
            t.pending = None
            if msg.outcome == Outcome.STAGED and t.state == "DISTRIBUTING":
                self._set(db, dep, t, "STAGED")
            elif msg.outcome == Outcome.ACTIVE and t.state == "STAGED":
                t.activated_at = self.clock()
                self._set(db, dep, t, "ACTIVE")
            elif msg.outcome in (Outcome.ROLLED_BACK, Outcome.ABORTED):
                t.undo = None
                self._set(db, dep, t, "ROLLED_BACK", msg.detail or "")
            elif msg.outcome in (Outcome.FAILED, Outcome.REJECTED) and t.undo:
                t.undo, t.error = None, f"rollback failed: {msg.detail}"
                log_event(db, "system", "target.rollback_failed", t.error, deployment_id=dep.id, device_id=t.device_id)
            elif msg.outcome in (Outcome.FAILED, Outcome.REJECTED):
                self._fail(db, dep, t, f"{msg.outcome}: {msg.detail}")
            self._advance(db, dep, outbox)

    def on_heartbeat(self, hb: Heartbeat) -> None:
        with self._step() as (db, outbox):
            device = db.get(Device, hb.device_id)
            if device is None:
                return
            device.state, device.last_seen, device.online = hb.state.model_dump(mode="json"), self.clock(), True
            targets = db.scalars(
                select(Target).join(Deployment).where(Target.device_id == hb.device_id, Deployment.state.in_(IN_FLIGHT))
            )
            for t in list(targets):
                dep = self._get(db, t.deployment_id)
                self._reconcile(db, dep, t, hb)
                self._advance(db, dep, outbox)

    def send_faults(self, device_id: str, faults: Faults, actor: str) -> None:
        with self._step() as (db, outbox):
            outbox.append(self._command(db, device_id, CommandType.SET_FAULTS, faults=faults))
            log_event(db, actor, "device.faults", faults.model_dump_json(), device_id=device_id)

    # ---------------------------------------------------------------- rollout steps

    @contextmanager
    def _step(self) -> Iterator[tuple[Session, list[Command]]]:
        outbox: list[Command] = []
        with self._lock:
            with transaction(self._sessions) as db:
                yield db, outbox
            for cmd in outbox:  # only after the commit, so state and messages cannot disagree
                try:
                    self._publish(cmd)
                    COMMANDS.labels(cmd.type.value).inc()
                except Exception as exc:
                    logger.warning("publishing %s to %s failed (%s); it will be resent", cmd.type, cmd.device_id, exc)

    def _advance(self, db: Session, dep: Deployment, outbox: list[Command]) -> None:
        if dep.state == "IN_PROGRESS":
            self._forward(db, dep, outbox)
        if dep.state == "ROLLING_BACK":
            self._backward(db, dep, outbox)

    def _forward(self, db: Session, dep: Deployment, outbox: list[Command]) -> None:
        model = ModelRef.model_validate(dep.model)
        health = HealthCriteria.model_validate(dep.health)
        while dep.state == "IN_PROGRESS":
            batch = [t for t in self._targets(db, dep.id) if t.batch == dep.current_batch]
            for t in batch:
                self._step_target(db, dep, t, model, health, outbox)
            failed = next((t for t in batch if t.state == "FAILED"), None)
            if failed:
                reason = f"{failed.device_id}: {failed.error}"
                self._start_rollback(db, dep, "system", reason, "automatic", outbox)
                return
            if not all(t.verified for t in batch):
                return
            if dep.current_batch + 1 == dep.batch_count:
                self._finish(db, dep, "COMPLETED", "all batches healthy")
                return
            dep.current_batch += 1
            log_event(db, "system", "deployment.next_batch", f"batch {dep.current_batch + 1}", deployment_id=dep.id)

    def _step_target(
        self, db: Session, dep: Deployment, t: Target, model: ModelRef, health: HealthCriteria, outbox: list[Command]
    ) -> None:
        now = self.clock()
        if t.state == "PENDING":
            device = db.get(Device, t.device_id)
            t.previous_model = ((device.state if device else None) or {}).get("active")
            path = f"/api/v1/device/artifacts/{model.name}/{model.version}"
            self._send(db, dep, t, CommandType.DEPLOY, outbox, model=model, artifact_path=path)
            self._set(db, dep, t, "DISTRIBUTING")
        elif t.state == "STAGED" and not t.activation_sent:
            t.activation_sent = True
            self._send(db, dep, t, CommandType.ACTIVATE, outbox, model=model)
        elif t.state in ("DISTRIBUTING", "STAGED"):
            waited = (now - t.state_since).total_seconds()
            if waited > health.ack_timeout_seconds or not self._resend_if_due(t, outbox):
                self._fail(db, dep, t, f"no acknowledgement after {waited:.0f} s and {t.attempts} attempts")
        elif t.state == "ACTIVE" and not t.verified:
            verdict, why = check_health(health, t.stats)
            if verdict == "PASS":
                t.verified = True
                log_event(db, "system", "target.healthy", why, deployment_id=dep.id, device_id=t.device_id)
            elif verdict == "FAIL":
                self._fail(db, dep, t, f"health check failed: {why}")
            elif t.activated_at and (now - t.activated_at).total_seconds() > health.health_timeout_seconds:
                self._fail(db, dep, t, f"not healthy within {health.health_timeout_seconds:.0f} s ({why})")

    def _start_rollback(
        self, db: Session, dep: Deployment, actor: str, reason: str, trigger: str, outbox: list[Command]
    ) -> None:
        dep.state, dep.reason, dep.updated_at = "ROLLING_BACK", reason, self.clock()
        ROLLBACKS.labels(trigger).inc()
        log_event(db, actor, "deployment.rolling_back", reason, deployment_id=dep.id)
        for t in self._targets(db, dep.id):
            if t.state == "PENDING":
                self._set(db, dep, t, "CANCELLED", "rollout stopped before this device")
            elif t.activation_sent and t.state != "ROLLED_BACK":
                t.undo, t.pending = "ROLLBACK", None  # it may be serving the new model: must be confirmed
            elif t.state in ("DISTRIBUTING", "STAGED"):
                t.undo, t.pending = "ABORT", None  # staged but never active: drop it
            elif t.state == "FAILED":  # failed before activation: nothing runs, a best-effort clean-up is enough
                outbox.append(self._command(db, t.device_id, CommandType.ABORT, deployment_id=dep.id, model=dep.model))

    def _backward(self, db: Session, dep: Deployment, outbox: list[Command]) -> None:
        model = ModelRef.model_validate(dep.model)
        targets = self._targets(db, dep.id)
        for t in targets:
            if t.undo and t.pending is None:
                if t.undo == "ROLLBACK":
                    self._send(db, dep, t, CommandType.ROLLBACK, outbox, rollback_to=t.previous_model)
                else:
                    self._send(db, dep, t, CommandType.ABORT, outbox, model=model)
            elif t.undo and not self._resend_if_due(t, outbox):
                t.error = f"rollback failed: {t.undo} not acknowledged after {t.attempts} attempts"
                t.undo, t.pending = None, None
                log_event(db, "system", "target.rollback_failed", t.error, deployment_id=dep.id, device_id=t.device_id)
        if not any(t.undo for t in targets):
            stuck = [t.device_id for t in targets if (t.error or "").startswith("rollback failed")]
            if stuck:
                self._finish(db, dep, "FAILED", f"rollback failed on {stuck}; needs manual attention")
            else:
                self._finish(db, dep, "ROLLED_BACK", dep.reason or "")

    def _reconcile(self, db: Session, dep: Deployment, t: Target, hb: Heartbeat) -> None:
        """Use the state the device reports to recover from a lost acknowledgement."""
        active = hb.state.active.model_dump() if hb.state.active else None
        staged = hb.state.staged.model_dump() if hb.state.staged else None
        if t.state == "DISTRIBUTING" and t.pending and staged == dep.model:
            t.pending = None
            self._set(db, dep, t, "STAGED", "seen in heartbeat")
        elif t.state == "STAGED" and t.activation_sent and t.pending and active == dep.model:
            t.pending, t.activated_at = None, self.clock()
            self._set(db, dep, t, "ACTIVE", "seen in heartbeat")
        elif t.undo == "ROLLBACK" and t.pending and active == t.previous_model and active != dep.model:
            t.undo, t.pending = None, None
            self._set(db, dep, t, "ROLLED_BACK", "seen in heartbeat")
        stats = hb.stats
        if t.state == "ACTIVE" and stats and (stats.name, stats.version) == (dep.model["name"], dep.model["version"]):
            t.stats = stats.model_dump()

    # ---------------------------------------------------------------- helpers

    def _command(self, db: Session, device_id: str, ctype: CommandType, **fields: Any) -> Command:
        device = db.get(Device, device_id)
        if device is None:
            raise NotFound(f"device {device_id} not found")
        device.generation += 1
        cmd = Command(
            command_id=uuid.uuid4().hex, type=ctype, device_id=device_id, generation=device.generation, **fields
        )
        return cmd.signed(device_secret(self._master, device_id))

    def _send(
        self, db: Session, dep: Deployment, t: Target, ctype: CommandType, outbox: list[Command], **f: Any
    ) -> None:
        cmd = self._command(db, t.device_id, ctype, deployment_id=dep.id, **f)
        t.pending, t.sent_at, t.attempts = cmd.model_dump(mode="json"), self.clock(), 1
        outbox.append(cmd)

    def _resend_if_due(self, t: Target, outbox: list[Command]) -> bool:
        """Resend the unacknowledged command after ``retry_seconds``. False once all attempts are used.
        The device recognises a resent command by its id and answers it again instead of re-running it."""
        if t.pending is None or t.sent_at is None or (self.clock() - t.sent_at).total_seconds() < self._retry:
            return True
        if t.attempts >= self._max_attempts:
            return False
        t.attempts, t.sent_at = t.attempts + 1, self.clock()
        outbox.append(Command.model_validate(t.pending))
        return True

    def _set(self, db: Session, dep: Deployment, t: Target, state: str, detail: str = "") -> None:
        t.state, t.state_since = state, self.clock()
        log_event(db, "system", f"target.{state.lower()}", detail, deployment_id=dep.id, device_id=t.device_id)

    def _fail(self, db: Session, dep: Deployment, t: Target, reason: str) -> None:
        t.pending, t.error = None, reason
        self._set(db, dep, t, "FAILED", reason)

    def _finish(self, db: Session, dep: Deployment, state: str, reason: str) -> None:
        dep.state, dep.reason, dep.updated_at = state, reason, self.clock()
        FINISHED.labels(state).inc()
        log_event(db, "system", f"deployment.{state.lower()}", reason, deployment_id=dep.id)

    def _incumbents(self, db: Session, devices: list[Device], mv: ModelVersion) -> list[Evidence]:
        """The versions of this model currently running in the group: what the candidate would replace."""
        running = {
            d.state["active"]["version"]
            for d in devices
            if d.state and d.state.get("active") and d.state["active"]["name"] == mv.name
        } - {mv.version}
        rows = db.scalars(select(ModelVersion).where(ModelVersion.name == mv.name, ModelVersion.version.in_(running)))
        return [Evidence(r.version, r.metrics, r.evaluation) for r in rows]

    def _get(self, db: Session, deployment_id: str) -> Deployment:
        dep = db.get(Deployment, deployment_id)
        if dep is None:
            raise NotFound(f"deployment {deployment_id} not found")
        return dep

    def _target(self, db: Session, deployment_id: str, device_id: str) -> Target | None:
        return db.scalar(select(Target).where(Target.deployment_id == deployment_id, Target.device_id == device_id))

    def _targets(self, db: Session, deployment_id: str) -> list[Target]:
        query = select(Target).where(Target.deployment_id == deployment_id).order_by(Target.batch, Target.device_id)
        return list(db.scalars(query))
