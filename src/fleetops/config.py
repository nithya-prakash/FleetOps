"""Settings from environment variables: FLEETOPS_* for the control plane, FLEETOPS_EDGE_* for agents."""

from __future__ import annotations

from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class ControlSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FLEETOPS_", env_file=".env", extra="ignore")

    api_key: SecretStr  # Bearer key for the management API
    device_key_master: SecretStr  # every device key is derived from this
    database_url: str = "sqlite:///data/fleetops.db"
    artifact_dir: Path = Path("data/artifacts")
    mqtt_host: str = "localhost"
    mqtt_port: int = 1883
    mqtt_username: str = "control-plane"
    mqtt_password: SecretStr = SecretStr("")
    simulation: bool = False  # enables the fault-injection endpoint
    retry_seconds: float = 10.0  # resend an unacknowledged command after this long
    max_attempts: int = 4
    offline_after_seconds: float = 15.0
    drift_every_seconds: float = 60.0
    drift_window: int = 500  # most recent prediction samples per model version
    drift_min_samples: int = 100


class EdgeSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FLEETOPS_EDGE_", extra="ignore")

    device_id: str
    device_secret: SecretStr
    control_plane_url: str = "http://localhost:8000"
    mqtt_host: str = "localhost"
    mqtt_port: int = 1883
    data_dir: Path = Path("data/edge")
    sensor_hz: float = 5.0
    sensor_seed: int = 1
    scenario: str = "normal"  # "drift" replays only cycles recorded with a failing cooler
    label_fraction: float = 0.2  # share of samples that carry the recorded ground truth
    heartbeat_seconds: float = 2.0
    flush_seconds: float = 2.0
    simulation: bool = False  # enables POST /network (simulated outage)
    http_port: int = 9100
