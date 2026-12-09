"""Against the real Mosquitto broker with the project's config (passwords + ACL). CI starts one;
locally: ``docker compose up -d mosquitto`` then ``make test-mqtt``. Skipped otherwise."""

from __future__ import annotations

import os
import threading
import time
import uuid

import pytest

from fleetops.bus import MqttBus
from fleetops.messages import device_secret

HOST = os.environ.get("FLEETOPS_TEST_MQTT_HOST")
PORT = int(os.environ.get("FLEETOPS_TEST_MQTT_PORT", "1883"))
pytestmark = pytest.mark.skipif(not HOST, reason="needs a real broker (FLEETOPS_TEST_MQTT_HOST)")


def connect(client_id: str, user: str, password: str) -> MqttBus:
    bus = MqttBus(HOST or "", PORT, client_id, user, password)
    bus.start()
    assert bus.wait_connected(10), f"{user} could not connect"
    return bus


def device(device_id: str, client_id: str) -> MqttBus:
    return connect(client_id, device_id, device_secret(os.environ["FLEETOPS_DEVICE_KEY_MASTER"], device_id))


def control_plane() -> MqttBus:
    return connect(f"cp-{uuid.uuid4().hex[:6]}", "control-plane", os.environ["FLEETOPS_MQTT_PASSWORD"])


def test_a_device_gets_commands_sent_while_it_was_offline() -> None:
    client_id = f"edge-01-{uuid.uuid4().hex[:6]}"
    received = threading.Event()
    edge = device("edge-01", client_id)
    edge.subscribe("fleetops/devices/edge-01/commands", lambda _t, _p: None)
    time.sleep(0.5)  # let the broker register the subscription
    edge.stop()  # offline; the broker keeps its session

    cp = control_plane()
    cp.publish("fleetops/devices/edge-01/commands", b"queued while offline")
    time.sleep(0.5)

    edge = MqttBus(
        HOST or "", PORT, client_id, "edge-01", device_secret(os.environ["FLEETOPS_DEVICE_KEY_MASTER"], "edge-01")
    )
    edge.subscribe(
        "fleetops/devices/edge-01/commands", lambda _t, p: received.set() if p == b"queued while offline" else None
    )
    edge.start()
    assert received.wait(10)
    edge.stop()
    cp.stop()


def test_acl_keeps_devices_to_their_own_topics() -> None:
    marker = uuid.uuid4().hex.encode()  # ignore heartbeats from any agents that happen to be running
    seen: list[tuple[str, bytes]] = []
    cp = control_plane()
    cp.subscribe("fleetops/devices/+/heartbeat", lambda t, p: seen.append((t, p)) if marker in p else None)
    time.sleep(0.5)
    edge = device("edge-02", f"edge-02-{uuid.uuid4().hex[:6]}")
    edge.publish("fleetops/devices/edge-01/heartbeat", b"pretending to be edge-01 " + marker)  # dropped by the ACL
    edge.publish("fleetops/devices/edge-02/heartbeat", marker)
    time.sleep(1.0)
    assert seen == [("fleetops/devices/edge-02/heartbeat", marker)]

    intruder = MqttBus(HOST or "", PORT, "intruder", "edge-02", "wrong-password")
    intruder.start()
    assert not intruder.wait_connected(3)
    for bus in (intruder, edge, cp):
        bus.stop()
