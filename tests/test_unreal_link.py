import asyncio
import io
import json
import socket
import threading
import time

import pytest
from PIL import Image

from vehicle_sim import live, place, sumo, unreal_link
from vehicle_sim.unreal_link import UnrealLink
from vehicle_sim.webots_sensors import Pose


def picture(kind: str) -> bytes:
    made = io.BytesIO()
    Image.new("RGB", (64, 36), (200, 40, 40)).save(made, kind)
    return made.getvalue()


def answer(time_s: float) -> bytes:
    camera, chase = picture("PNG"), picture("JPEG")
    sizes = {"camera": len(camera), "chase": len(chase)}
    return json.dumps({"time_s": time_s, "pictures": sizes}).encode() + b"\n" + camera + chase


def until(done, seconds=5.0):
    end = time.monotonic() + seconds
    while not (result := done()):
        assert time.monotonic() < end, "nothing came"
        time.sleep(0.005)
    return result


@pytest.fixture
def link():
    link = UnrealLink(3, 0)
    yield link
    link.close()


def connect(link):
    client = socket.create_connection(("127.0.0.1", link.port), 5.0)
    lines = client.makefile("rb")
    welcome = json.loads(lines.readline())
    until(lambda: link.connected)
    return client, lines, welcome


def test_poses_go_out_and_pictures_come_back(link):
    poses = [Pose(1.0, 2.0, 0.0), Pose(0.0, 0.0, 1.5707963), Pose(0.0, 0.0, 0.0)]
    assert not link.ask(0.0, poses, [])  # nobody there: not counted as skipped
    client, lines, welcome = connect(link)
    assert len(welcome["colors"]) == 3 and welcome["colors"][0] is None
    assert link.ask(0.1, poses, ["red", None], focus=2)
    assert not link.ask(0.2, poses, ["red", None]) and link.skipped == 1
    order = json.loads(lines.readline())
    assert order["cars"][:2] == [[100.0, -200.0, 0.0], [0.0, 0.0, -90.0]]
    assert order["lamps"] == ["red", None] and order["focus"] == 2
    client.sendall(answer(order["time_s"]))
    seen = until(link.pictures)
    assert seen.time_s == 0.1 and list(seen.jpegs) == ["camera", "chase"]
    assert all(jpeg.startswith(b"\xff\xd8") for jpeg in seen.jpegs.values())
    assert link.pictures() is None and link.ask(0.3, poses, [])


@pytest.mark.parametrize("last_words", [b"", b"nonsense\n", b'{"time_s":0,"pictures":{"x":5}}\n'])
def test_unreal_may_go_and_come_back(link, last_words):
    client, lines, _ = connect(link)
    client.sendall(last_words)
    lines.close()
    client.close()
    until(lambda: not link.connected)
    client, lines, _ = connect(link)
    assert link.ask(1.0, [Pose(0, 0, 0)], [])
    assert json.loads(lines.readline())["time_s"] == 1.0


def test_only_an_open_question_may_take_too_long(link, monkeypatch):
    monkeypatch.setattr(unreal_link, "SILENCE_S", 0.2)
    held = connect(link)
    time.sleep(0.5)
    assert link.connected and link.ask(1.0, [Pose(0, 0, 0)], [])
    time.sleep(0.3)
    link.ask(1.1, [Pose(0, 0, 0)], [])
    until(lambda: not link.connected)
    held[0].close()


def test_a_live_run_shows_the_pictures(tmp_path):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    orders = []

    def unreal():
        client = None
        while client is None:
            try:
                client = socket.create_connection(("127.0.0.1", port), 5.0)
            except ConnectionRefusedError:
                time.sleep(0.02)
        with client, client.makefile("rb") as lines:
            lines.readline()
            try:
                for line in lines:
                    orders.append(json.loads(line))
                    client.sendall(answer(orders[-1]["time_s"]))
            except OSError:
                pass

    threading.Thread(target=unreal, daemon=True).start()
    options = live.LiveOptions(
        stream_port=0, foxglove_port=0, recording=tmp_path / "run.mcap", unreal_port=port
    )
    report = asyncio.run(live.run(sumo.on_place("munich", vehicles=2, seconds=3), options))
    assert report.unreal_frames >= 20
    lights = place.load("munich").traffic_lights
    assert len(orders[0]["cars"]) == 2 and len(orders[0]["lamps"]) == len(lights)
    data = (tmp_path / "run.mcap").read_bytes()
    assert b"/selected/chase" in data and b"/selected/camera" in data
