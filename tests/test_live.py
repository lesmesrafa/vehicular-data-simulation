import asyncio
import json
from collections import Counter

import pytest
from foxglove.websocket import Parameter

from vehicle_sim import live, stream, sumo
from vehicle_sim.fleet import Batch
from vehicle_sim.sensors import Gps, Imu
from vehicle_sim.vehicle_model import Signals

SECONDS = 4


def free_port():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def listen(port, name):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(f"{name}\n".encode())
    lines = [json.loads(line) async for line in reader]
    writer.close()
    return lines


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """A short live run of three vehicles, with two clients and a recording."""
    recording = tmp_path_factory.mktemp("live") / "run.mcap"
    port = free_port()

    async def go():
        ready = asyncio.Event()
        run = asyncio.create_task(
            live.run(
                sumo.Scenario(vehicles=3, seconds=SECONDS),
                live.LiveOptions(stream_port=port, foxglove_port=free_port(), recording=recording),
                ready,
            )
        )
        waiting = asyncio.create_task(ready.wait())
        await asyncio.wait({run, waiting}, return_when=asyncio.FIRST_COMPLETED)
        if run.done():
            run.result()
        clients = await asyncio.gather(*(listen(port, n) for n in ("car-1", "car-3", "nobody")))
        return await run, clients

    report, clients = asyncio.run(go())
    return report, clients, recording


def test_runs_at_the_speed_of_the_clock(session):
    report, _, _ = session
    assert report.simulated_s == pytest.approx(SECONDS)
    assert report.wall_s == pytest.approx(SECONDS, abs=0.5)
    assert report.clients_dropped == 0


def test_a_client_gets_every_line_and_knows_it(session):
    report, (first, third, _), _ = session
    for lines in (first, third):
        assert lines[-1] == {"end": True, "lines": len(lines) - 1}
        times = [line["time_us"] for line in lines[:-1]]
        assert times == sorted(times)
    assert report.lines_sent == len(first) + len(third) - 2


def test_every_sensor_keeps_its_rate(session):
    _, (lines, _, _), _ = session
    count = Counter(line["sensor"] for line in lines[:-1])
    # The client connects just after the start, so it may miss the first step.
    expected = {name: rate for name, rate, _ in stream.LINES} | {"imu": 100, "gps": 10}
    assert set(count) == set(expected)
    for name, rate in expected.items():
        assert count[name] == pytest.approx(rate * SECONDS, abs=max(2, rate * 0.1)), name


def test_an_unknown_vehicle_is_refused(session):
    _, (_, _, refused), _ = session
    assert len(refused) == 1 and "error" in refused[0]


def test_the_recording_has_the_map_and_every_vehicle(session):
    data = session[2].read_bytes()
    assert data.startswith(b"\x89MCAP") and data.endswith(b"\x89MCAP0\r\n")
    for topic in (b"/fleet/gps", b"/car-1/signals", b"/car-3/imu"):
        assert topic in data


def test_a_client_that_does_not_read_is_dropped(monkeypatch):
    monkeypatch.setattr(stream, "MOST_WAITING_BYTES", 100_000)
    signals = [
        Signals(n / 100, 36.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 40.0, -3.0, 90.0, False, False)
        for n in range(100)
    ]
    gps, imu = Gps("a", 0.0), Imu("b")
    batch = Batch(signals, [imu.measure(s) for s in signals], [gps.measure(signals[0])])

    async def go():
        server = stream.StreamServer(frozenset({"car-1"}))
        await server.start("127.0.0.1", 0)
        _, writer = await asyncio.open_connection("127.0.0.1", server.port)
        writer.write(b"car-1\n")
        while not server.clients:
            await asyncio.sleep(0.01)
        for _ in range(2000):
            server.send({"car-1": batch})
            await asyncio.sleep(0)
            if server.clients_dropped:
                break
        left = server.clients
        await server.stop()
        writer.close()
        return server.clients_dropped, left

    assert asyncio.run(go()) == (1, 0)


def test_a_real_place_is_shown_again_to_whoever_comes_later(tmp_path):
    from vehicle_sim import place
    from vehicle_sim.dashboard import Health
    from vehicle_sim.fleet import Vehicle
    from vehicle_sim.foxglove_view import FoxgloveView
    from vehicle_sim.state import VehicleState

    scenario = sumo.on_place("munich")
    view = FoxgloveView("127.0.0.1", free_port(), tmp_path / "run.mcap")
    trip = sumo.Trip("Ludwigstraße", [(0.0, 0.0), (10.0, 0.0)], 3)
    view.open_place(place.load("munich"), scenario.origin, ["car-1"], {"car-1": [trip]})
    sent = Counter()
    for topic, channel in list(view._scenes.items()):
        view._scenes[topic] = type(
            "Spy", (), {"log": lambda _, message, log_time, c=channel, t=topic: (
                sent.update([t]), c.log(message, log_time=log_time))}
        )()  # fmt: skip
    car = Vehicle("car-1", 1, 650.0)
    car.advance(VehicleState(0.0, 48.14925, 11.57525, 90.0, 0.0, 0.0))

    def step(n):
        state = VehicleState(n * 0.05, 48.14925, 11.57525, 90.0, 0.0, 0.0)
        view.show_place({"car-1": car.advance(state)}, {}, Health())

    step(1)
    once = Counter(sent)
    assert set(once) == {"/scene", "/scene/cars", "/scene/lights", "/scene/trip"}
    step(2)
    assert sent == once  # nothing changed, nothing sent
    view._listener.on_subscribe(None, type("Channel", (), {"topic": "/scene"}))
    step(3)
    assert sent["/scene"] == 2 * once["/scene"] and sent["/scene/cars"] == once["/scene/cars"]
    view.close()


def test_anyone_can_select_another_car(tmp_path):
    from vehicle_sim import place
    from vehicle_sim.dashboard import Health
    from vehicle_sim.fleet import Vehicle
    from vehicle_sim.foxglove_view import FoxgloveView
    from vehicle_sim.state import VehicleState

    names = ["car-1", "car-2"]
    trips = {name: [sumo.Trip(f"Street of {name}", [(0.0, 0.0), (9.0, 0.0)], 3)] for name in names}
    cars = {name: Vehicle(name, 1, 650.0) for name in names}
    view = FoxgloveView("127.0.0.1", free_port(), tmp_path / "run.mcap")
    view.open_place(place.load("munich"), sumo.on_place("munich").origin, names, trips)
    states = []
    view._dashboard._state = type("Spy", (), {"log": lambda _, m, log_time: states.append(m)})()

    def step(n):
        batches = {
            name: car.advance(VehicleState(n * 0.05, 48.149, 11.575 + at / 1000, 90.0, 0.0, 0.0))
            for at, (name, car) in enumerate(cars.items())
        }
        view.show(batches)
        view.show_place(batches, {}, Health())

    def choose(value):
        answer = view._listener.on_set_parameters(None, [Parameter("selected_car", value=value)])
        return answer[0].get_value()

    for n in range(1, 4):
        step(n)
    assert states[-1]["car"] == "car-1"
    assert choose("car-2") == "car-2"
    for n in range(4, 8):
        step(n)
    assert (states[-1]["car"], states[-1]["destination"]) == ("car-2", "Street of car-2")
    assert [choose(value) for value in ("car-9", "", 1, "2", 1.0, float("nan"), True)] == [
        "car-2", "car-2", "car-1", "car-2", "car-1", "car-1", "car-1"]  # fmt: skip
    view.close()
