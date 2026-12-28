"""Runs the fleet at the speed of the clock and sends it to the stream and to Foxglove."""

import asyncio
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from vehicle_sim import fleet, sumo
from vehicle_sim.foxglove_view import FoxgloveView
from vehicle_sim.stream import StreamServer


@dataclass(frozen=True, slots=True)
class LiveOptions:
    host: str = "127.0.0.1"
    stream_port: int = 7800
    foxglove_port: int | None = 8765  # None: no Foxglove
    recording: Path | None = None  # an MCAP file, only with Foxglove


@dataclass(slots=True)
class LiveReport:
    """How well the run kept up. Late means that a step was ready after its time."""

    vehicles: int
    simulated_s: float = 0.0
    wall_s: float = 0.0
    values: int = 0
    lines_sent: int = 0
    clients_dropped: int = 0
    busy_share: float = 0.0  # part of the time spent working; at 1 it cannot keep up
    latest_ms: float = 0.0
    late_steps: int = 0  # by more than one step
    late_ms_by_minute: list[float] = field(default_factory=list)  # the latest of each minute

    def as_dict(self) -> dict:
        return {
            key: round(value, 3) if isinstance(value, float) else value
            for key, value in asdict(self).items()
        }


async def run(
    scenario: sumo.Scenario, options: LiveOptions, ready: asyncio.Event | None = None
) -> LiveReport:
    """Drive the scenario in real time. ``ready`` is set once clients can connect."""
    report = LiveReport(vehicles=scenario.vehicles)
    names = frozenset(sumo.vehicle_name(n) for n in range(1, scenario.vehicles + 1))
    stream = StreamServer(names)
    view = None
    busy = 0.0
    with tempfile.TemporaryDirectory(prefix="vehicle-sim-") as work:
        steps = fleet.run(
            sumo.drive(scenario, Path(work)), seed=scenario.seed, altitude_m=scenario.altitude_m
        )
        try:
            next(steps)  # the traffic gets going, faster than the clock
            await stream.start(options.host, options.stream_port)
            if options.foxglove_port is not None:
                view = FoxgloveView(options.host, options.foxglove_port, options.recording)
            if ready:
                ready.set()
            started, stream.start_us = time.monotonic(), time.time_ns() // 1000
            if view:
                view.start_us = stream.start_us
            while True:
                begun = time.monotonic()
                try:
                    time_s, batches = next(steps)
                except StopIteration:
                    break
                stream.send(batches)
                if view:
                    view.show(batches)
                report.values += sum(batch.values for batch in batches.values())
                report.simulated_s = time_s
                now = time.monotonic()
                busy += now - begun
                late = now - started - time_s
                late_ms = max(0.0, late * 1000)
                report.latest_ms = max(report.latest_ms, late_ms)
                report.late_steps += late > scenario.step_s
                minute = int((time_s - 1e-6) // 60)
                if minute == len(report.late_ms_by_minute):
                    report.late_ms_by_minute.append(0.0)
                report.late_ms_by_minute[minute] = round(
                    max(report.late_ms_by_minute[minute], late_ms), 1
                )
                # Also when late: the clients must get their turn.
                await asyncio.sleep(max(0.0, -late))
            report.wall_s = time.monotonic() - started
            report.busy_share = busy / report.wall_s if report.wall_s else 0.0
        finally:
            await stream.stop()
            if view:
                view.close()
            steps.close()
    report.lines_sent, report.clients_dropped = stream.lines_sent, stream.clients_dropped
    return report
