"""Rollouts end to end: control plane, MQTT (in memory) and three real edge agents."""

from __future__ import annotations

from conftest import DEVICES, Fleet

from fleetops.engine import ROLLBACKS, plan_batches
from fleetops.messages import RolloutStrategy


def events(fleet: Fleet, dep_id: str) -> list[str]:
    return [e["action"] for e in fleet.client.get(f"/api/v1/events?deployment_id={dep_id}").json()]


def test_batches_start_with_the_canary() -> None:
    devices = [f"d{i}" for i in range(10)]
    assert plan_batches(devices, RolloutStrategy(canary_count=1, batch_percent=50)) == [
        ["d0"],
        ["d1", "d2", "d3", "d4", "d5"],
        ["d6", "d7", "d8", "d9"],
    ]
    assert plan_batches(devices[:2], RolloutStrategy(canary_count=5)) == [["d0", "d1"]]


def test_healthy_rollout_goes_canary_first_then_the_rest(fleet: Fleet) -> None:
    dep_id = fleet.deploy(1, strategy={"canary_count": 1, "batch_percent": 33})  # 3 batches of 1
    assert fleet.deployment(dep_id)["batch"] == "1/3"
    final = fleet.finish(dep_id)

    assert final["state"] == "COMPLETED"
    assert all(t["state"] == "ACTIVE" and t["verified"] for t in final["targets"])
    assert all(fleet.active(d) == 1 for d in DEVICES)
    log = events(fleet, dep_id)
    assert log.count("deployment.next_batch") == 2
    distributing = [i for i, e in enumerate(log) if e == "target.distributing"]
    assert distributing[0] < log.index("target.healthy") < distributing[1]  # followers wait for a healthy canary


def test_failing_canary_rolls_back_and_spares_the_rest(fleet_on_v1: Fleet) -> None:
    fleet = fleet_on_v1
    fleet.faults("edge-01", fail_inference=[2])

    final = fleet.finish(fleet.deploy(2))

    assert final["state"] == "ROLLED_BACK"
    assert "edge-01: health check failed: inference error rate 100%" in final["reason"]
    states = {t["device_id"]: t["state"] for t in final["targets"]}
    assert states == {"edge-01": "ROLLED_BACK", "edge-02": "CANCELLED", "edge-03": "CANCELLED"}
    assert all(fleet.active(d) == 1 for d in DEVICES)  # the canary is back on v1, the others never left it
    assert fleet.agents["edge-02"].store.state.staged is None


def test_corrupted_download_is_rejected_before_anything_runs_it(fleet_on_v1: Fleet) -> None:
    fleet = fleet_on_v1
    fleet.faults("edge-01", corrupt_download=[2])

    final = fleet.finish(fleet.deploy(2))

    assert final["state"] == "ROLLED_BACK"
    assert "checksum mismatch" in final["reason"]
    assert fleet.active("edge-01") == 1
    assert fleet.agents["edge-01"].store.state.staged is None


def test_unreachable_canary_times_out_and_the_rollout_stops(fleet_on_v1: Fleet) -> None:
    fleet = fleet_on_v1
    fleet.agents["edge-01"].set_network(False)

    final = fleet.finish(fleet.deploy(2))

    assert final["state"] == "ROLLED_BACK"
    assert "no acknowledgement" in final["reason"]
    assert [t["state"] for t in final["targets"]] == ["FAILED", "CANCELLED", "CANCELLED"]
    assert all(fleet.active(d) == 1 for d in DEVICES)


def test_lost_acknowledgements_are_recovered_from_heartbeats(fleet: Fleet) -> None:
    for agent in fleet.agents.values():  # devices act on commands, but every acknowledgement gets lost
        send = agent._publish
        agent._publish = lambda ch, msg, send=send: getattr(msg, "kind", "") == "ack" or send(ch, msg)  # type: ignore[method-assign]

    assert fleet.finish(fleet.deploy(1))["state"] == "COMPLETED"
    assert any("seen in heartbeat" in (e["detail"] or "") for e in fleet.client.get("/api/v1/events").json())


def test_quality_gate_blocks_a_worse_model_before_any_device_is_touched(fleet_on_v1: Fleet) -> None:
    fleet = fleet_on_v1
    strict = {
        "metrics": {"bench_precision": {"max_regression": 0.02}, "bench_false_positive_rate": {"max_regression": 0}}
    }
    r = fleet.client.post(
        "/api/v1/deployments",
        json={"model_name": "anomaly-detector", "model_version": 2, "group": "line-a", "quality_gate": strict},
    )

    assert r.status_code == 422
    report = r.json()["quality"]
    assert report["compared_against"] == [1]
    assert any(f.startswith("bench_precision regressed: 0.8112 vs v1 0.8829") for f in report["failures"])
    assert fleet.broker.pump() == 0  # no command was sent
    assert all(fleet.active(d) == 1 for d in DEVICES)

    relaxed = {"metrics": {"bench_f1": {"max_regression": 0.02}, "bench_recall": {"min": 0.85}}}
    dep_id = fleet.deploy(2, quality_gate=relaxed)
    assert fleet.finish(dep_id)["state"] == "COMPLETED"
    assert all(fleet.active(d) == 2 for d in DEVICES)


def test_manual_rollback_returns_every_device_to_the_previous_model(fleet_on_v1: Fleet) -> None:
    fleet = fleet_on_v1
    dep_id = fleet.deploy(2)
    assert fleet.finish(dep_id)["state"] == "COMPLETED"

    r = fleet.client.post(f"/api/v1/deployments/{dep_id}/rollback", json={"reason": "operator saw odd alarms"})
    assert r.status_code == 200

    final = fleet.finish(dep_id)
    assert final["state"] == "ROLLED_BACK"
    assert final["reason"] == "operator saw odd alarms"
    assert all(fleet.active(d) == 1 for d in DEVICES)


def test_one_rollout_per_group_at_a_time(fleet: Fleet) -> None:
    fleet.deploy(1)
    r = fleet.client.post(
        "/api/v1/deployments", json={"model_name": "anomaly-detector", "model_version": 2, "group": "line-a"}
    )
    assert r.status_code == 409


def test_rollback_counter_exists_before_the_first_rollback() -> None:
    # The RolloutRolledBack alert uses increase(), which needs the series to start at 0.
    triggers = {s.labels["trigger"] for m in ROLLBACKS.collect() for s in m.samples}
    assert {"automatic", "manual"} <= triggers
