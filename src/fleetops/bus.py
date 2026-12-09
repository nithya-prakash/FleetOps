"""MQTT transport. ``MqttBus`` talks to Mosquitto; ``MemoryBroker`` is an in-process stand-in for tests."""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import paho.mqtt.client as mqtt

logger = logging.getLogger(__name__)
Handler = Callable[[str, bytes], None]


class Disconnected(Exception):
    """Publishing while the connection is down."""


@dataclass
class Will:
    """Message the broker publishes for a client that vanishes without saying goodbye."""

    topic: str
    payload: bytes


def matches(pattern: str, topic: str) -> bool:
    """MQTT wildcard match: ``+`` is one level, ``#`` everything below."""
    p, t = pattern.split("/"), topic.split("/")
    for i, seg in enumerate(p):
        if seg == "#":
            return True
        if i >= len(t) or seg not in ("+", t[i]):
            return False
    return len(p) == len(t)


class MqttBus:
    def __init__(
        self,
        host: str,
        port: int,
        client_id: str,
        username: str,
        password: str,
        will: Will | None = None,
        on_connect: Callable[[], None] | None = None,
    ) -> None:
        self._host, self._port = host, port
        self._subs: list[tuple[str, Handler]] = []
        self._on_connect = on_connect
        self._connected = threading.Event()
        # clean_session=False: the broker keeps QoS 1 commands for a device while it is offline
        self._client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id, clean_session=False)
        self._client.username_pw_set(username, password)
        if will:
            self._client.will_set(will.topic, will.payload, qos=1, retain=True)
        self._client.reconnect_delay_set(1, 30)
        self._client.on_connect = self._handle_connect
        self._client.on_disconnect = lambda *_: self._connected.clear()
        self._client.on_message = self._handle_message

    @property
    def connected(self) -> bool:
        return self._connected.is_set()

    def subscribe(self, pattern: str, handler: Handler) -> None:
        self._subs.append((pattern, handler))
        if self.connected:
            self._client.subscribe(pattern, qos=1)

    def start(self) -> None:
        self._client.connect_async(self._host, self._port, keepalive=30)
        self._client.loop_start()

    def stop(self) -> None:
        self._client.disconnect()
        self._client.loop_stop()

    def wait_connected(self, timeout: float) -> bool:
        return self._connected.wait(timeout)

    def drop_network(self) -> None:
        """Simulated outage: the control plane notices through missing heartbeats."""
        self.stop()
        self._connected.clear()

    def restore_network(self) -> None:
        self.start()

    def publish(self, topic: str, payload: bytes, retain: bool = False) -> None:
        if not self.connected:
            raise Disconnected(topic)
        info = self._client.publish(topic, payload, qos=1, retain=retain)
        if info.rc != mqtt.MQTT_ERR_SUCCESS:
            raise Disconnected(f"{topic}: rc={info.rc}")

    def _handle_connect(self, client: mqtt.Client, _ud: Any, _flags: Any, reason: Any, _props: Any) -> None:
        if reason.is_failure:
            logger.error("MQTT connection refused: %s", reason)
            return
        for pattern, _ in self._subs:
            client.subscribe(pattern, qos=1)
        self._connected.set()
        if self._on_connect:
            self._on_connect()

    def _handle_message(self, _client: mqtt.Client, _ud: Any, msg: mqtt.MQTTMessage) -> None:
        for pattern, handler in self._subs:
            if matches(pattern, msg.topic):
                try:
                    handler(msg.topic, msg.payload)
                except Exception:
                    logger.exception("handler failed for %s", msg.topic)


class MemoryBroker:
    """In-process broker for tests: messages wait in a queue until ``pump()`` delivers them in order."""

    def __init__(self) -> None:
        self.clients: list[MemoryBus] = []
        self.queue: deque[tuple[MemoryBus, str, bytes]] = deque()

    def route(self, topic: str, payload: bytes) -> None:
        for client in self.clients:
            if client.connected and any(matches(p, topic) for p, _ in client.subs):
                self.queue.append((client, topic, payload))

    def pump(self) -> int:
        delivered = 0
        while self.queue:
            client, topic, payload = self.queue.popleft()
            if client.connected:  # a client that dropped off loses what was in flight
                client.deliver(topic, payload)
                delivered += 1
        return delivered


class MemoryBus:
    def __init__(self, broker: MemoryBroker, will: Will | None = None) -> None:
        self.broker, self.will = broker, will
        self.subs: list[tuple[str, Handler]] = []
        self.connected = False
        broker.clients.append(self)

    def subscribe(self, pattern: str, handler: Handler) -> None:
        self.subs.append((pattern, handler))

    def start(self) -> None:
        self.connected = True

    def stop(self) -> None:
        self.connected = False

    def drop_network(self) -> None:
        self.connected = False
        if self.will:
            self.broker.route(self.will.topic, self.will.payload)

    def restore_network(self) -> None:
        self.connected = True

    def publish(self, topic: str, payload: bytes, retain: bool = False) -> None:
        if not self.connected:
            raise Disconnected(topic)
        self.broker.route(topic, payload)

    def deliver(self, topic: str, payload: bytes) -> None:
        for pattern, handler in self.subs:
            if matches(pattern, topic):
                handler(topic, payload)
