"""Runs the fleet at the speed of the clock and sends it to the stream and to Foxglove."""

import asyncio
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from vehicle_sim import fleet, place, sumo
from vehicle_sim.dashboard import Health
from vehicle_sim.foxglove_view import FoxgloveView, car_pose
from vehicle_sim.stream import StreamServer
from vehicle_sim.unreal_link import UnrealLink
from vehicle_sim.vss_car import VssFleet
from vehicle_sim.webots_sensors import WebotsSensors


@dataclass(frozen=True, slots=True)
class LiveOptions:
    host: str = "127.0.0.1"
    stream_port: int = 7800
    foxglove_port: int | None = 8765  # None: no Foxglove
    recording: Path | None = None  # an MCAP file, only with Foxglove
    sensors: bool = False  # camera and LiDAR on the selected vehicle: a real place and Foxglove
    unreal_port: int | None = None  # pictures by Unreal: a real place and Foxglove
    webots: Path | None = None  # the folder of Webots; None: where it usually is
    picture: tuple[int, int] = (1280, 720)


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
    frames: int = 0  # pictures and LiDAR turns shown, 10 a second when all is well
    frames_skipped: int = 0
    unreal_frames: int = 0
    unreal_skipped: int = 0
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
    everyone = [sumo.vehicle_name(n) for n in range(1, scenario.vehicles + 1)]
    first = everyone[0]
    stream = StreamServer(frozenset(everyone))
    vss = VssFleet(everyone, scenario.seed, scenario.origin)
    view = sensors = unreal = None
    busy = late_ms = 0.0
    points = 0
    looks = options.sensors or options.unreal_port is not None
    if looks and (scenario.place is None or options.foxglove_port is None):
        raise ValueError("camera and LiDAR need a real place and Foxglove")
    with tempfile.TemporaryDirectory(prefix="vehicle-sim-") as work:
        traffic = sumo.Traffic(scenario, Path(work))
        steps = fleet.run(traffic.drive(), seed=scenario.seed, altitude_m=scenario.altitude_m)
        try:
            next(steps)  # the traffic gets going, faster than the clock
            await stream.start(options.host, options.stream_port)
            if options.foxglove_port is not None:
                view = FoxgloveView(options.host, options.foxglove_port, options.recording)
            if view and scenario.place:
                scene = place.load(scenario.place)
                view.open_place(scene, scenario.origin, everyone, traffic.trips, vss)
                if looks:
                    view.open_sensors(*options.picture)
                if options.unreal_port is not None:
                    unreal = UnrealLink(len(everyone), options.unreal_port, *options.picture)
                if options.sensors:
                    sensors = WebotsSensors(scene, everyone[1:], options.webots, *options.picture)
                    await asyncio.to_thread(sensors.wait)
            if ready:
                ready.set()
            vss.trips = traffic.trips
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
                if batches[first].gps:  # ten times a second
                    wanted = stream.wants_vss | ({view.selected} if view else set())
                    now_s = batches[first].signals[-1].time_s
                    for name in vss.advance(batches, stream.start_us, wanted):
                        stream.send_vss(name, now_s, vss.cars[name], vss.cars[name].take())
                        if view:
                            view.show_vss(name, now_s, vss.cars[name])
                if view:
                    view.show(batches)
                    if scenario.place:
                        health = Health(
                            late_ms=late_ms,
                            clients=stream.clients,
                            sensors=sensors is not None,
                            frames=report.frames,
                            frames_skipped=sensors.skipped if sensors else 0,
                            points=points,
                        )
                        view.show_place(batches, traffic.lights, health)
                if sensors:
                    if frame := sensors.frame():
                        view.show_lidar(frame)
                        if not (unreal and unreal.connected):
                            view.show_picture(frame.time_s, frame.jpeg)
                        report.frames += 1
                        points = len(frame.points) // 12
                if unreal and (seen := unreal.pictures()):
                    for name, jpeg in seen.jpegs.items():
                        view.show_picture(seen.time_s, jpeg, name)
                    report.unreal_frames += 1
                if (sensors or unreal) and batches[first].gps:  # ten times a second
                    poses = {n: car_pose(scenario.origin, b) for n, b in batches.items()}
                    lamps, now_s = scene.lamps(traffic.lights), batches[first].signals[-1].time_s
                    if sensors:
                        sensors.ask(now_s, poses, view.selected, lamps)
                    if unreal:
                        focus = everyone.index(view.selected)
                        unreal.ask(now_s, [poses[name] for name in everyone], lamps, focus)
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
            if sensors:
                sensors.close()
                report.frames_skipped = sensors.skipped
            if unreal:
                unreal.close()
                report.unreal_skipped = unreal.skipped
            if view:
                view.close()
            steps.close()
    report.lines_sent, report.clients_dropped = stream.lines_sent, stream.clients_dropped
    return report
