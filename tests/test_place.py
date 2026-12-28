import math
import os
import time
from pathlib import Path

import numpy as np
import pytest

from vehicle_sim import dashboard, model3d, place, sumo, webots_sensors, webots_world
from vehicle_sim.geo import LocalOrigin
from vehicle_sim.vehicle_model import Signals

SECONDS = 320  # long enough for the first trip


@pytest.fixture(scope="module")
def scene():
    return place.load("munich")


@pytest.fixture(scope="module")
def driven(tmp_path_factory):
    """One car on real streets: its states and, for each, the traffic lights."""
    scenario = sumo.on_place("munich", vehicles=1, seconds=SECONDS)
    traffic = sumo.Traffic(scenario, tmp_path_factory.mktemp("place"))
    states, lights = [], []
    for step in traffic.drive():
        states.append(step["car-1"])
        lights.append(traffic.lights)
    return scenario, traffic, states, lights


def test_local_metres_and_degrees_agree():
    origin = LocalOrigin(48.14925, 11.57525)
    assert origin.to_local(*origin.to_geo(321.0, -456.0)) == pytest.approx((321.0, -456.0))
    # One minute of latitude is a nautical mile, 1852 m, at 45 degrees.
    assert LocalOrigin(45.0, 0.0).to_local(45.0 + 1 / 60, 0.0)[1] == pytest.approx(1852, abs=1)


def test_the_car_parks_at_each_destination_and_goes_on(driven):
    scenario, traffic, states, _ = driven
    assert states[-1].trip >= 1
    leaves = next(n for n, state in enumerate(states) if state.trip == 1)
    trip = traffic.trips["car-1"][0]
    before = states[:leaves]
    parked = [state for state in before[-60 * 20 :] if state.speed_mps < 0.1]
    assert len(parked) > sumo.PARKED_S[0] * 20 * 0.9
    x, y = scenario.origin.to_local(parked[-1].latitude, parked[-1].longitude)
    a, b = trip.path[-2:]
    length = math.dist(a, b)
    off = abs((b[0] - a[0]) * (a[1] - y) - (a[0] - x) * (b[1] - a[1])) / length
    assert off < 12.0  # beside the street of the destination


def test_the_car_stays_on_the_streets(driven, scene):
    scenario, _, states, _ = driven
    corners = np.vstack([
        np.array(mesh["points"])[mesh["triangles"]]
        for mesh in (scene.data["sunny"]["roads"], scene.data["shady"]["roads"])
    ])  # fmt: skip
    a, b, c = (corners[n::3] for n in range(3))

    def side(p, q, at):
        return (q[:, 0] - p[:, 0]) * (at[1] - p[:, 1]) - (q[:, 1] - p[:, 1]) * (at[0] - p[:, 0])

    moving = [state for state in states[::20] if state.speed_mps > 3.0]
    assert len(moving) > 50
    for state in moving:
        at = scenario.origin.to_local(state.latitude, state.longitude)
        inside = (side(a, b, at) >= 0) & (side(b, c, at) >= 0) & (side(c, a, at) >= 0)
        assert inside.any(), at


def test_the_lights_change_and_every_one_is_shown(driven, scene):
    _, _, _, lights = driven
    assert lights[0] != lights[-1] or len({str(step) for step in lights}) > 1
    assert len(scene.traffic_lights) > 20
    assert all(scene.lamps(lights[0]))


def test_the_world_for_webots(scene, tmp_path):
    world = webots_world.write(scene, ["car-2"], 640, 360, tmp_path).read_text()
    assert world.count("{") == world.count("}") and world.count("[") == world.count("]")
    assert 'controller "<extern>"' in world and "DEF OTHER0" in world


@pytest.mark.skipif("WEBOTS_HOME" not in os.environ, reason="needs Webots")
def test_the_lidar_sees_the_buildings_where_they_are(scene):
    sensors = webots_sensors.WebotsSensors(
        scene, [], Path(os.environ["WEBOTS_HOME"]), 320, 180, port=1311
    )
    try:
        sensors.wait()
        light = scene.traffic_lights[0]
        x, y = light.x, light.y
        pose = webots_sensors.pose_of(x, y, 30.0)
        sensors.ask(0.0, {"car-1": pose}, "car-1")
        deadline = time.monotonic() + 20
        while (frame := sensors.frame()) is None and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        sensors.close()
    assert frame and frame.jpeg.startswith(b"\xff\xd8")
    points = np.frombuffer(frame.points, np.float32).reshape(-1, 3)
    # Between the LiDAR and the first eaves: walls, but also trees and poles.
    points = points[(points[:, 2] > 0.3) & (points[:, 2] < 2.0)][::20]
    assert len(points) > 50
    cos, sin = math.cos(pose.yaw), math.sin(pose.yaw)
    east = pose.x + cos * points[:, 0] - sin * points[:, 1]
    north = pose.y + sin * points[:, 0] + cos * points[:, 1]
    walls = np.array([
        (*a, *b) for house in scene.buildings
        for ring in house.rings for a, b in zip(ring, ring[1:] + ring[:1], strict=True)
    ])  # fmt: skip
    a, along = walls[:, :2], walls[:, 2:] - walls[:, :2]
    off = []
    for at in np.stack([east, north], axis=1):
        share = np.clip(((at - a) * along).sum(1) / (along**2).sum(1), 0, 1)
        off.append(np.hypot(*(a + share[:, None] * along - at).T).min())
    assert np.median(off) < 0.05


def test_every_picture_and_model_survives_a_file(scene, tmp_path):
    before = place.parts(scene)
    file = tmp_path / "place.glb"
    file.write_bytes(model3d.write_glb(before))
    after = model3d.read_glb(file)
    assert [part.material for part in after] == [part.material for part in before]
    for a, b in zip(before, after, strict=True):
        assert np.allclose(a.points, b.points) and np.allclose(a.places, b.places, atol=1e-4)
        assert (a.corners == b.corners).all()


def test_the_walls_look_at_the_street(scene):
    house = place.Building(10.0, 2, [[(0, 0), (8, 0), (8, 6), (0, 6)]])
    for part in place._walls([house]):
        middle = part.points.reshape(-1, 3, 3).mean(1)[:, :2]
        outwards = ((middle - [4, 3]) * part.normals[::3, :2]).sum(1)
        assert (outwards > 0).all()


def test_the_sound_has_no_gaps():
    def signals(speed):
        return Signals(0, speed, 0, 30, 0, 0, 0, 0, 0, 0, 0, False, False)

    sound = dashboard.Sound()
    pieces = [np.frombuffer(sound.play([signals(30.0)] * 5), "<i2").astype(int) for _ in range(20)]
    assert all(len(piece) == dashboard.AUDIO_HZ // 20 for piece in pieces)
    joined = np.abs(np.diff(np.concatenate(pieces)))
    inside = max(np.abs(np.diff(piece)).max() for piece in pieces)
    assert joined.max() <= inside * 1.5
