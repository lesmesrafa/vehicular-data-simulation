"""The live stream: one TCP port, one JSON line per sensor and sample.

A client connects, sends the name of a vehicle and a line break, and from then on gets the lines
of that vehicle:

    {"sensor":"speed","time_us":1798483200010000,"speed_kmh":42.17}

``time_us`` is Unix time in microseconds. The last line is ``{"end":true,"lines":N}``, with the
number of lines sent before it, so that a client can tell whether it got them all. An unknown
name gets ``{"error":...}`` and is hung up on.

``car-7 vss`` instead of ``car-7`` gives every VSS signal of the vehicle, one per line: first all
of them, and then up to ten times a second those that have changed:

    {"sensor":"vss","time_us":1798483200100000,"path":"Vehicle.Speed","value":42.17}

A client that does not read fast enough is disconnected: it must not hold up the others, and
leaving out lines without a word would be worse.
"""

import asyncio
import contextlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field

from vehicle_sim.fleet import Batch
from vehicle_sim.sensors import GpsFix, ImuSample
from vehicle_sim.vehicle_model import RATE_HZ, Signals
from vehicle_sim.vss_car import VssCar
from vehicle_sim.vss_catalogue import catalogue

MOST_WAITING_BYTES = 4_000_000  # about half a minute of one vehicle
HELLO_TIMEOUT_S = 10.0
VSS = " vss"

# Sensor, rate and values, as text ready for the line.
LINES: tuple[tuple[str, int, Callable[[Signals], str]], ...] = (
    ("speed", 100, lambda s: f'"speed_kmh":{s.speed_kmh:.6f}'),
    ("accelerator", 100, lambda s: f'"accelerator_percent":{s.accelerator_percent:.6f}'),
    ("brake", 50, lambda s: f'"brake_kpa":{s.brake_kpa:.6f}'),
    ("steering", 100, lambda s: f'"steering_deg":{s.steering_deg:.6f},'
                                f'"steering_speed_dps":{s.steering_speed_dps:.6f}'),
    ("yaw_rate", 100, lambda s: f'"yaw_rate_dps":{s.yaw_rate_dps:.6f}'),
    ("position", 100, lambda s: f'"latitude":{s.latitude:.9f},"longitude":{s.longitude:.9f},'
                                f'"heading_deg":{s.heading_deg:.6f}'),
    ("turn_signals", 25, lambda s: f'"left":{int(s.turn_left)},"right":{int(s.turn_right)}'),
)  # fmt: skip


def _imu(s: ImuSample) -> str:
    return (
        f'"accel_x_mps2":{s.accel_x_mps2:.6f},"accel_y_mps2":{s.accel_y_mps2:.6f},'
        f'"accel_z_mps2":{s.accel_z_mps2:.6f},"gyro_x_dps":{s.gyro_x_dps:.6f},'
        f'"gyro_y_dps":{s.gyro_y_dps:.6f},"gyro_z_dps":{s.gyro_z_dps:.6f}'
    )


def _gps(s: GpsFix) -> str:
    return (
        f'"latitude":{s.latitude:.9f},"longitude":{s.longitude:.9f},'
        f'"altitude_m":{s.altitude_m:.3f},"course_deg":{s.course_deg:.3f},'
        f'"speed_kmh":{s.speed_kmh:.3f},"accuracy_m":{s.accuracy_m:.3f}'
    )


def encode(batch: Batch, start_us: int) -> tuple[bytes, int]:
    """The lines of a batch, in order of time, and how many they are."""

    fixes = {fix.time_s: fix for fix in batch.gps}
    lines = []
    for signals, imu in zip(batch.signals, batch.imu, strict=True):
        time_us = start_us + round(signals.time_s * 1_000_000)
        number = round(signals.time_s * RATE_HZ)
        for sensor, rate_hz, values in LINES:
            if number % (RATE_HZ // rate_hz) == 0:
                lines.append(f'{{"sensor":"{sensor}","time_us":{time_us},{values(signals)}}}\n')
        lines.append(f'{{"sensor":"imu","time_us":{time_us},{_imu(imu)}}}\n')
        if fix := fixes.get(signals.time_s):
            lines.append(f'{{"sensor":"gps","time_us":{time_us},{_gps(fix)}}}\n')
    return "".join(lines).encode(), len(lines)


@dataclass(eq=False, slots=True)
class _Client:
    writer: asyncio.StreamWriter
    lines: int = 0
    fresh: bool = True  # has not got anything yet


@dataclass(slots=True)
class StreamServer:
    """Sends each vehicle's lines to whoever asked for it."""

    names: frozenset[str]
    start_us: int = 0
    lines_sent: int = 0
    clients_dropped: int = 0
    _clients: dict[str, list[_Client]] = field(default_factory=dict)  # by what they sent
    _server: asyncio.Server | None = None

    @property
    def clients(self) -> int:
        return sum(len(clients) for clients in self._clients.values())

    @property
    def port(self) -> int:
        assert self._server is not None, "the server has not started"
        return self._server.sockets[0].getsockname()[1]

    async def start(self, host: str, port: int) -> None:
        self._server = await asyncio.start_server(self._welcome, host, port)

    async def _welcome(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            hello = await asyncio.wait_for(reader.readline(), HELLO_TIMEOUT_S)
        except (TimeoutError, ValueError, ConnectionError):
            writer.close()
            return
        name = " ".join(hello.decode("utf-8", "replace").split())
        if name.removesuffix(VSS) not in self.names:
            writer.write(b'{"error":"there is no vehicle with that name"}\n')
            writer.close()
            return
        self._clients.setdefault(name, []).append(_Client(writer))

    def send(self, batches: dict[str, Batch]) -> None:
        for name, clients in self._clients.items():
            if clients and not name.endswith(VSS) and batches[name].signals:
                data, lines = encode(batches[name], self.start_us)
                for client in list(clients):
                    self._give(name, client, data, lines)

    @property
    def wants_vss(self) -> set[str]:
        """The vehicles whose VSS signals someone listens to."""
        return {name.removesuffix(VSS) for name, clients in self._clients.items()
                if clients and name.endswith(VSS)}  # fmt: skip

    def send_vss(self, name: str, time_s: float, car: VssCar, changed: dict[str, object]) -> None:
        time_us = self.start_us + round(time_s * 1_000_000)
        for client in list(self._clients.get(name + VSS, ())):
            values = {path: car.get(path) for path in catalogue()} if client.fresh else changed
            client.fresh = False
            head = f'{{"sensor":"vss","time_us":{time_us},"path":'
            data = "".join(f'{head}"{path}","value":{json.dumps(value)}}}\n'
                           for path, value in values.items())  # fmt: skip
            self._give(name + VSS, client, data.encode(), len(values))

    def _give(self, name: str, client: _Client, data: bytes, lines: int) -> None:
        waiting = client.writer.transport.get_write_buffer_size()
        if client.writer.is_closing() or waiting > MOST_WAITING_BYTES:
            self.clients_dropped += waiting > MOST_WAITING_BYTES
            client.writer.transport.abort()
            self._clients[name].remove(client)
            return
        client.writer.write(data)
        client.lines += lines
        self.lines_sent += lines

    async def stop(self) -> None:
        """Say goodbye to every client and close the port."""
        if self._server:
            self._server.close()
        for clients in self._clients.values():
            for client in clients:
                client.writer.write(f'{{"end":true,"lines":{client.lines}}}\n'.encode())
                client.writer.close()
                with contextlib.suppress(TimeoutError, ConnectionError):
                    await asyncio.wait_for(client.writer.wait_closed(), 5.0)
        self._clients.clear()
