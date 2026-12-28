import math
import os
import time
from pathlib import Path

import numpy as np
import pytest

from vehicle_sim import place, sumo, webots_sensors, webots_world
from vehicle_sim.geo import LocalOrigin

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
    corners = np.array(scene.roads.points)[:, :2]
    a, b, c = (corners[scene.roads.triangles[n::3]] for n in range(3))

    def side(p, q, at):
        return (q[:, 0] - p[:, 0]) * (at[1] - p[:, 1]) - (q[:, 1] - p[:, 1]) * (at[0] - p[:, 0])

    moving = [state for state in states[::20] if state.speed_mps > 3.0]
    assert len(moving) > 50
    for state in moving:
        at = scenario.origin.to_local(state.latitude, state.longitude)
        inside = (side(a, b, at) >= 0) & (side(b, c, at) >= 0) & (side(c, a, at) >= 0)
        assert inside.any(), at


def test_the_lights_change_and_every_stop_line_has_one(driven, scene):
    _, _, _, lights = driven
    assert lights[0] != lights[-1] or len({str(step) for step in lights}) > 1
    for line in scene.stop_lines:
        assert line.number < len(lights[0][line.light])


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
        x, y, _ = scene.stop_lines[0].ends[0]
        pose = webots_sensors.pose_of(x, y, 30.0)
        sensors.ask(0.0, {"car-1": pose}, "car-1")
        deadline = time.monotonic() + 20
        while (frame := sensors.frame()) is None and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        sensors.close()
    assert frame and frame.jpeg.startswith(b"\xff\xd8")
    points = np.frombuffer(frame.points, np.float32).reshape(-1, 3)
    points = points[points[:, 2] > 0.5][::50]  # above the horizon there are only walls
    assert len(points) > 50
    cos, sin = math.cos(pose.yaw), math.sin(pose.yaw)
    east = pose.x + cos * points[:, 0] - sin * points[:, 1]
    north = pose.y + sin * points[:, 0] + cos * points[:, 1]
    walls = np.array([
        (*a, *b) for house in scene.buildings
        for a, b in zip(house.outline, house.outline[1:] + house.outline[:1], strict=True)
    ])  # fmt: skip
    a, along = walls[:, :2], walls[:, 2:] - walls[:, :2]
    off = []
    for at in np.stack([east, north], axis=1):
        share = np.clip(((at - a) * along).sum(1) / (along**2).sum(1), 0, 1)
        off.append(np.hypot(*(a + share[:, None] * along - at).T).min())
    assert np.median(off) < 0.05
