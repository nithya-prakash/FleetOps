"""Drift statistics on the real rig data, and the drift check over what devices report."""

from __future__ import annotations

import numpy as np
from conftest import Fleet

from fleetops.drift import build_reference, evaluate_drift, labelled_quality
from fleetops.hydraulic import FEATURES, stream_pool, training_arrays


def sample(scenario: str, n: int = 500, seed: int = 0) -> np.ndarray:
    x, _ = stream_pool(scenario)
    return x[np.random.default_rng(seed).choice(len(x), size=n)]


def test_same_regime_is_ok_and_a_failing_cooler_alerts_on_every_sensor() -> None:
    reference = build_reference(FEATURES, training_arrays()[0])

    status, _ = evaluate_drift(reference, FEATURES, sample("normal"))
    assert status == "OK"

    status, features = evaluate_drift(reference, FEATURES, sample("drift"))
    assert status == "ALERT"
    assert [f["status"] for f in features] == ["ALERT"] * 5

    assert evaluate_drift(reference, FEATURES, sample("drift", n=50))[0] == "INSUFFICIENT_DATA"


def test_labelled_quality() -> None:
    assert labelled_quality([True, False], [None, None]) == {"measured": False}
    q = labelled_quality([True, True, False, False], [True, False, True, None])
    assert (q["precision"], q["recall"], q["labelled_samples"]) == (0.5, 0.5, 3)


def test_drift_check_flags_the_device_with_the_failing_cooler(fleet_on_v1: Fleet) -> None:
    fleet = fleet_on_v1
    fleet.agents["edge-03"]._sensor.__init__(3, "drift", 1.0)  # type: ignore[misc]  # edge-03's cooler fails
    for _ in range(25):
        fleet.step(samples=10)

    reports = {r["device_id"]: r for r in fleet.client.post("/api/v1/drift/run").json()}
    assert reports["edge-01"]["status"] == "OK"
    assert reports["edge-03"]["status"] == "ALERT"
    assert reports["edge-03"]["quality"]["measured"] is True
    alerts = [e for e in fleet.client.get("/api/v1/events").json() if e["action"] == "drift.alert"]
    assert [e["device_id"] for e in alerts] == ["edge-03"]
