"""Management API: keys, device credentials, training through the API."""

from __future__ import annotations

from conftest import MASTER, Fleet

from fleetops.messages import device_secret


def test_management_api_needs_the_key(fleet: Fleet) -> None:
    assert fleet.client.get("/api/v1/devices", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert fleet.client.get("/api/v1/devices", headers={"Authorization": ""}).status_code == 401
    assert fleet.client.get("/healthz", headers={"Authorization": ""}).status_code == 200
    assert len(fleet.client.get("/api/v1/devices").json()) == 3


def test_artifacts_only_go_to_registered_devices_with_their_own_key(fleet: Fleet) -> None:
    def get(device_id: str, key: str, version: int = 1) -> int:
        headers = {"X-Device-ID": device_id, "Authorization": f"Bearer {key}"}
        return fleet.client.get(f"/api/v1/device/artifacts/anomaly-detector/{version}", headers=headers).status_code

    assert get("edge-01", device_secret(MASTER, "edge-01")) == 200
    assert get("edge-01", device_secret(MASTER, "edge-02")) == 401  # another device's key
    assert get("edge-99", device_secret(MASTER, "edge-99")) == 403  # valid key, unregistered device
    assert get("edge-01", device_secret(MASTER, "edge-01"), version=9) == 404


def test_train_registers_the_next_version(fleet: Fleet) -> None:
    r = fleet.client.post(
        "/api/v1/models/train",
        json={"model_name": "anomaly-detector", "params": {"seed": 7, "epochs": 2, "n_samples": 300}},
    )
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["version"] == 3  # v1 and v2 are registered by the test fleet
    assert body["evaluation"]["suite"] == "hydraulic-benchmark-v1"
    versions = fleet.client.get("/api/v1/models/anomaly-detector/versions").json()
    assert [v["version"] for v in versions] == [1, 2, 3]

    bad = fleet.client.post("/api/v1/models/train", json={"model_name": "Bad Name"})
    assert bad.status_code == 422


def test_fault_injection_needs_simulation_mode(fleet: Fleet) -> None:
    fleet.cp.s.simulation = False
    assert fleet.client.post("/api/v1/devices/edge-01/faults", json={"fail_inference": [1]}).status_code == 404
