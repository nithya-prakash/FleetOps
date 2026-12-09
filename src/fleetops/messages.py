"""Messages shared by the control plane and the edge agents.

MQTT topics are ``fleetops/devices/{device_id}/{channel}``. Devices publish ``heartbeat``, ``status`` and
``predictions``; the control plane publishes ``commands``. Each command is signed with the target device's
own key (HMAC-SHA256), so a device only obeys the control plane, even if someone else can publish.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ROOT = "fleetops/devices"
NAME = r"^[a-z][a-z0-9_-]{1,62}$"
DEVICE_ID = r"^[A-Za-z0-9][A-Za-z0-9_-]{1,62}$"


def utcnow() -> datetime:
    return datetime.now(UTC)


def topic(device_id: str, channel: str) -> str:
    return f"{ROOT}/{device_id}/{channel}"


def device_secret(master: str, device_id: str) -> str:
    """Per-device key derived from the master key. A device only ever sees its own."""
    return hmac.new(master.encode(), f"device:{device_id}".encode(), hashlib.sha256).hexdigest()


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelRef(Strict):
    """A registered model version plus the checksum of its bundle."""

    name: str = Field(pattern=NAME)
    version: int = Field(ge=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    def __str__(self) -> str:
        return f"{self.name}:{self.version}"


class HealthCriteria(Strict):
    """What a freshly activated model must show before the rollout moves on."""

    ack_timeout_seconds: float = Field(default=60, gt=0)
    observation_seconds: float = Field(default=10, ge=0)
    min_inferences: int = Field(default=20, ge=0)
    max_error_rate: float = Field(default=0.05, ge=0, le=1)
    max_p95_latency_ms: float = Field(default=50, gt=0)
    health_timeout_seconds: float = Field(default=120, gt=0)


class RolloutStrategy(Strict):
    """The first ``canary_count`` devices go first; the rest follow in batches of ``batch_percent``."""

    canary_count: int = Field(default=1, ge=1)
    batch_percent: int = Field(default=100, ge=1, le=100)


class CommandType(StrEnum):
    DEPLOY = "DEPLOY"  # download, verify and stage; the active model keeps serving
    ACTIVATE = "ACTIVATE"  # switch the staged model to active
    ROLLBACK = "ROLLBACK"  # switch back to the model that was active before
    ABORT = "ABORT"  # drop a staged model that was never activated
    SET_FAULTS = "SET_FAULTS"  # simulation only


class Faults(Strict):
    """Deterministic failure injection, keyed by model version (simulation only)."""

    corrupt_download: list[int] = Field(default_factory=list)
    fail_inference: list[int] = Field(default_factory=list)


class Command(Strict):
    command_id: str
    type: CommandType
    device_id: str = Field(pattern=DEVICE_ID)
    generation: int = Field(ge=1)  # grows with every command to this device; older ones are stale
    deployment_id: str | None = None
    model: ModelRef | None = None  # DEPLOY, ACTIVATE, ABORT
    artifact_path: str | None = None  # DEPLOY: where the bundle can be downloaded
    rollback_to: ModelRef | None = None  # ROLLBACK: None means "no model"
    faults: Faults | None = None
    signature: str = ""

    def _mac(self, secret: str) -> str:
        body = json.dumps(self.model_dump(mode="json", exclude={"signature"}), sort_keys=True, separators=(",", ":"))
        return hmac.new(secret.encode(), body.encode(), hashlib.sha256).hexdigest()

    def signed(self, secret: str) -> Command:
        return self.model_copy(update={"signature": self._mac(secret)})

    def verify(self, secret: str) -> bool:
        return hmac.compare_digest(self._mac(secret), self.signature)


class Outcome(StrEnum):
    STAGED = "STAGED"
    ACTIVE = "ACTIVE"
    ROLLED_BACK = "ROLLED_BACK"
    ABORTED = "ABORTED"
    ACCEPTED = "ACCEPTED"
    FAILED = "FAILED"
    REJECTED = "REJECTED"  # bad signature or stale generation


class ModelState(Strict):
    active: ModelRef | None = None
    staged: ModelRef | None = None
    previous: ModelRef | None = None
    last_generation: int = 0


class Status(Strict):
    """Presence (``online``, or ``offline`` as the MQTT last will) or the acknowledgement of a command."""

    kind: Literal["online", "offline", "ack"]
    device_id: str
    sent_at: datetime
    command_id: str | None = None
    command_type: CommandType | None = None
    deployment_id: str | None = None
    outcome: Outcome | None = None
    detail: str | None = None


class ModelStats(Strict):
    """How the active model has done since it was activated."""

    name: str
    version: int
    inference_count: int
    inference_errors: int
    latency_p95_ms: float
    active_seconds: float


class Heartbeat(Strict):
    device_id: str
    sent_at: datetime
    state: ModelState
    stats: ModelStats | None = None
    buffered_predictions: int = 0


class Prediction(Strict):
    ts: datetime
    model_name: str
    model_version: int
    features: list[float]
    score: float
    anomaly: bool
    label: bool | None = None  # recorded ground truth, sent for a share of samples


class PredictionBatch(Strict):
    device_id: str
    samples: list[Prediction] = Field(max_length=500)
