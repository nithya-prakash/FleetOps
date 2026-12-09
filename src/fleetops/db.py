"""SQLite tables (SQLAlchemy). The rollout engine keeps all its state here, so a restart loses nothing."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    DateTime,
    Dialect,
    ForeignKey,
    String,
    TypeDecorator,
    UniqueConstraint,
    create_engine,
    event,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from fleetops.messages import utcnow

Json = dict[str, Any]


class UTCDateTime(TypeDecorator[datetime]):
    """SQLite has no time zones: store UTC, hand back timezone-aware values."""

    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value: datetime | None, _dialect: Dialect) -> datetime | None:
        return value.astimezone(UTC).replace(tzinfo=None) if value else None

    def process_result_value(self, value: datetime | None, _dialect: Dialect) -> datetime | None:
        return value.replace(tzinfo=UTC) if value else None


class Base(DeclarativeBase):
    type_annotation_map = {Json: JSON, datetime: UTCDateTime}  # noqa: RUF012 (SQLAlchemy's documented form)


class Device(Base):
    __tablename__ = "devices"
    device_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    group: Mapped[str] = mapped_column(String(64), index=True)
    registered_at: Mapped[datetime] = mapped_column(default=utcnow)
    online: Mapped[bool] = mapped_column(default=False)
    last_seen: Mapped[datetime | None]
    state: Mapped[Json | None]  # ModelState from the last heartbeat
    generation: Mapped[int] = mapped_column(default=0)  # of the last command sent to it


class ModelVersion(Base):
    __tablename__ = "model_versions"
    __table_args__ = (UniqueConstraint("name", "version"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(64))
    version: Mapped[int]
    sha256: Mapped[str] = mapped_column(String(64))
    size_bytes: Mapped[int]
    params: Mapped[Json]
    metrics: Mapped[Json]
    evaluation: Mapped[Json]  # what the benchmark metrics were measured on
    reference: Mapped[Json]  # training distribution for drift checks
    features: Mapped[list[str]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class Deployment(Base):
    __tablename__ = "deployments"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    model: Mapped[Json]  # ModelRef
    group: Mapped[str] = mapped_column(String(64), index=True)
    state: Mapped[str] = mapped_column(String(16))
    strategy: Mapped[Json]
    health: Mapped[Json]
    batch_count: Mapped[int]
    current_batch: Mapped[int] = mapped_column(default=0)
    quality: Mapped[Json | None]
    reason: Mapped[str | None]
    created_by: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow)


class Target(Base):
    """One device in one deployment."""

    __tablename__ = "targets"
    id: Mapped[int] = mapped_column(primary_key=True)
    deployment_id: Mapped[str] = mapped_column(ForeignKey("deployments.id"), index=True)
    device_id: Mapped[str] = mapped_column(ForeignKey("devices.device_id"))
    batch: Mapped[int]
    state: Mapped[str] = mapped_column(String(16))
    state_since: Mapped[datetime] = mapped_column(default=utcnow)
    previous_model: Mapped[Json | None]  # what to roll back to
    pending: Mapped[Json | None]  # last command sent and not yet acknowledged
    sent_at: Mapped[datetime | None]
    attempts: Mapped[int] = mapped_column(default=0)
    activation_sent: Mapped[bool] = mapped_column(default=False)
    activated_at: Mapped[datetime | None]
    verified: Mapped[bool] = mapped_column(default=False)
    undo: Mapped[str | None] = mapped_column(String(16))  # ROLLBACK or ABORT still owed during a rollback
    stats: Mapped[Json | None]  # latest ModelStats while ACTIVE
    error: Mapped[str | None]


class Sample(Base):
    """One edge inference, kept for drift checks."""

    __tablename__ = "samples"
    id: Mapped[int] = mapped_column(primary_key=True)
    device_id: Mapped[str] = mapped_column(String(64))
    model_name: Mapped[str] = mapped_column(String(64))
    model_version: Mapped[int] = mapped_column(index=True)
    ts: Mapped[datetime]
    features: Mapped[list[float]] = mapped_column(JSON)
    anomaly: Mapped[bool]
    label: Mapped[bool | None]


class DriftReport(Base):
    __tablename__ = "drift_reports"
    id: Mapped[int] = mapped_column(primary_key=True)
    device_id: Mapped[str] = mapped_column(String(64))
    model_name: Mapped[str] = mapped_column(String(64))
    model_version: Mapped[int]
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    status: Mapped[str] = mapped_column(String(24))
    sample_count: Mapped[int]
    features: Mapped[list[Json]] = mapped_column(JSON)
    quality: Mapped[Json]


class Event(Base):
    """Audit trail: who or what changed what, and why."""

    __tablename__ = "events"
    id: Mapped[int] = mapped_column(primary_key=True)
    at: Mapped[datetime] = mapped_column(default=utcnow)
    actor: Mapped[str] = mapped_column(String(64))
    action: Mapped[str] = mapped_column(String(64))
    deployment_id: Mapped[str | None] = mapped_column(String(32), index=True)
    device_id: Mapped[str | None] = mapped_column(String(64))
    detail: Mapped[str | None]


def make_sessions(url: str) -> sessionmaker[Session]:
    engine = create_engine(url, connect_args={"check_same_thread": False, "timeout": 30})

    @event.listens_for(engine, "connect")
    def _wal(conn: Any, _record: Any) -> None:  # readers do not block the writer
        conn.execute("PRAGMA journal_mode=WAL")

    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)


@contextmanager
def transaction(sessions: sessionmaker[Session]) -> Iterator[Session]:
    with sessions() as db, db.begin():
        yield db


def log_event(db: Session, actor: str, action: str, detail: str = "", **ids: str | None) -> None:
    db.add(Event(actor=actor, action=action, detail=detail or None, **ids))
