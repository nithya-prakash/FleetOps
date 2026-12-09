"""Edge agent behaviour on its own: signed commands, offline inference, restart recovery."""

from __future__ import annotations

import uuid

from conftest import MASTER, Fleet

from fleetops.db import Sample
from fleetops.messages import Command, CommandType, Outcome, device_secret


def command(device_id: str, generation: int, key: str = MASTER, **fields: object) -> Command:
    cmd = Command(command_id=uuid.uuid4().hex, type=CommandType.SET_FAULTS, device_id=device_id, generation=generation)
    return cmd.model_copy(update=fields).signed(device_secret(key, device_id))


def test_only_signed_and_fresh_commands_are_obeyed(fleet: Fleet) -> None:
    agent = fleet.agents["edge-01"]
    forged = command("edge-01", 100, key="someone-elses-key")
    assert agent.handle(forged).outcome == Outcome.REJECTED

    tampered = command("edge-01", 100).model_copy(update={"generation": 101})
    assert agent.handle(tampered).outcome == Outcome.REJECTED

    good = command("edge-01", 100)
    first = agent.handle(good)
    assert first.outcome == Outcome.ACCEPTED
    assert agent.handle(good) == first  # a resent command gets the same answer and is not run twice
    assert agent.handle(command("edge-01", 99)).outcome == Outcome.REJECTED  # older than the last one


def test_inference_continues_offline_and_results_arrive_later(fleet_on_v1: Fleet) -> None:
    fleet = fleet_on_v1
    agent = fleet.agents["edge-02"]
    agent.set_network(False)
    fleet.broker.pump()

    for _ in range(5):
        fleet.step()
    assert len(agent.buffer) == 25  # 5 steps x 5 samples, all predicted locally
    devices = {d["device_id"]: d for d in fleet.client.get("/api/v1/devices").json()}
    assert devices["edge-02"]["online"] is False  # the broker sent its last will

    fleet.step(seconds=20)
    agent.set_network(True)
    agent.announce()
    fleet.broker.pump()
    assert len(agent.buffer) == 0
    with fleet.cp.sessions() as db:
        assert db.query(Sample).filter(Sample.device_id == "edge-02").count() >= 25
    assert {d["device_id"]: d for d in fleet.client.get("/api/v1/devices").json()}["edge-02"]["online"] is True


def test_restart_comes_back_on_the_active_model(fleet_on_v1: Fleet) -> None:
    fleet = fleet_on_v1
    restarted = fleet.add_agent("edge-03")  # same data directory, new process
    assert restarted.inference.ref is not None and restarted.inference.ref.version == 1

    path = restarted.store.path(restarted.inference.ref)
    path.write_bytes(path.read_bytes()[:-10])  # the file got damaged while the device was off
    damaged = fleet.add_agent("edge-03")
    assert damaged.inference.ref is None
    assert damaged.store.state.active is None
