"""A real SUMO run, written as CSV files and read back."""

import csv
import math

import pytest

from vehicle_sim import sumo
from vehicle_sim.cli import START_UNIX, simulate
from vehicle_sim.csv_session import FILES

SECONDS = 90


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    folder = tmp_path_factory.mktemp("session")
    rows = simulate(sumo.Scenario(vehicles=5, seconds=SECONDS), folder)
    read = {}
    for file in FILES:
        with (folder / file.name).open(newline="") as lines:
            read[file.name] = list(csv.DictReader(lines))
    assert rows == sum(len(table) for table in read.values())
    return read


def column(session, file, name):
    return [float(row[name]) for row in session[file]]


def test_every_file_has_its_rate_and_its_times(session):
    for file in FILES:
        rows = session[file.name]
        assert len(rows) == SECONDS * file.rate_hz
        times = [row["unix_timestamp"] for row in rows]
        assert times[0] == f"{START_UNIX}.000000000"
        assert times == sorted(set(times))


def test_the_vehicle_drives_and_turns(session):
    speed = column(session, "vel.csv", "speed")
    assert min(speed) >= 0
    assert 30 < max(speed) < 70
    assert max(abs(v) for v in column(session, "steer.csv", "steer_angle")) > 60
    turns = session["turn_signal.csv"]
    assert any(row["lturn"] == "1" or row["rturn"] == "1" for row in turns)


def test_values_stay_plausible(session):
    assert all(0 <= v <= 100 for v in column(session, "accel_pedal.csv", "pedalangle(percent)"))
    assert all(0 <= v < 15_000 for v in column(session, "brake_pedal.csv", "pedalpressure(kPa)"))
    assert max(abs(v) for v in column(session, "steer.csv", "steer_angle")) <= 540
    assert max(abs(v) for v in column(session, "steer.csv", "steer_speed")) < 1200
    speed, yaw = column(session, "vel.csv", "speed"), column(session, "yaw.csv", "yaw(degree/s)")
    sideways = [v / 3.6 * math.radians(abs(y)) for v, y in zip(speed, yaw, strict=True)]
    assert max(sideways) < 6  # m/s2: brisk, but on dry road


def test_the_position_agrees_with_speed_and_course(session):
    latitude = column(session, "rtk_pos.csv", "lng")  # swapped in the dataset
    longitude = column(session, "rtk_pos.csv", "lat")
    speed = column(session, "vel.csv", "speed")
    course = column(session, "rtk_track.csv", "GPS_Roll")
    yaw = column(session, "yaw.csv", "yaw(degree/s)")
    metre = math.radians(1) * 6_378_137
    driven = 0.0
    for i in range(0, len(speed) - 10, 10):
        north = (latitude[i + 10] - latitude[i]) * metre
        east = (longitude[i + 10] - longitude[i]) * metre * math.cos(math.radians(latitude[i]))
        driven += math.hypot(north, east)
        if speed[i] > 20 and all(abs(y) < 0.2 for y in yaw[max(0, i - 100) : i + 10]):
            bearing = math.degrees(math.atan2(east, north)) % 360
            assert abs((bearing - course[i] + 180) % 360 - 180) < 6
    assert driven == pytest.approx(sum(speed) / 3.6 / 100, rel=0.05)


def test_the_same_seed_gives_the_same_drive(tmp_path):
    for name in ("a", "b"):
        simulate(sumo.Scenario(vehicles=2, seconds=5), tmp_path / name)
    for file in FILES:
        first, second = (tmp_path / name / file.name for name in ("a", "b"))
        assert first.read_bytes() == second.read_bytes()
