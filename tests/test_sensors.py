import math
import statistics

import pytest

from vehicle_sim.fleet import Vehicle
from vehicle_sim.sensors import Drift
from vehicle_sim.state import VehicleState


def drive(speed=10.0, turn_dps=0.0, seconds=60, seed=1, name="car-1"):
    """A vehicle at a steady speed and turn. Its position is left still: only errors move it."""
    vehicle = Vehicle(name, seed, altitude_m=650.0)
    signals, imu, gps = [], [], []
    for step in range(seconds * 20 + 1):
        t = step * 0.05
        batch = vehicle.advance(
            VehicleState(t, 40.0, -3.0, (90 + turn_dps * t) % 360, speed, 0.0, False, False)
        )
        signals += batch.signals
        imu += batch.imu
        gps += batch.gps
    return signals, imu, gps


def test_rates():
    signals, imu, gps = drive(seconds=10)
    assert (len(signals), len(imu), len(gps)) == (1000, 1000, 100)
    assert gps[1].time_s - gps[0].time_s == pytest.approx(0.1)


def test_imu_standing_still_feels_only_gravity():
    _, imu, _ = drive(speed=0.0)
    assert statistics.fmean(s.accel_x_mps2 for s in imu) == pytest.approx(0.0, abs=0.2)
    assert statistics.fmean(s.accel_y_mps2 for s in imu) == pytest.approx(0.0, abs=0.2)
    assert statistics.fmean(s.accel_z_mps2 for s in imu) == pytest.approx(9.81, abs=0.2)


def test_imu_turning_right_is_negative_in_iso_8855():
    _, imu, _ = drive(speed=10.0, turn_dps=20.0)
    steady = imu[200:]
    assert statistics.fmean(s.gyro_z_dps for s in steady) == pytest.approx(-20.0, abs=0.5)
    sideways = -10.0 * math.radians(20.0)
    assert statistics.fmean(s.accel_y_mps2 for s in steady) == pytest.approx(sideways, abs=0.2)


def test_gps_is_off_by_a_few_metres():
    signals, _, gps = drive(seconds=600)
    metres = 111_320.0
    north = [(fix.latitude - 40.0) * metres for fix in gps]
    assert 0.3 < statistics.pstdev(north) < 3.0
    assert max(map(abs, north)) < 10.0
    # The error wanders; it does not jump about from fix to fix.
    jumps = [abs(b - a) for a, b in zip(north, north[1:], strict=False)]
    assert statistics.fmean(jumps) < 0.6


def test_gps_keeps_its_course_when_stopped():
    _, _, gps = drive(speed=0.0)
    assert len({fix.course_deg for fix in gps}) == 1


def test_errors_are_repeatable_and_differ_between_vehicles():
    assert drive(seconds=1) == drive(seconds=1)
    assert drive(seconds=1)[2] != drive(seconds=1, name="car-2")[2]


def test_drift_keeps_its_size():
    import random

    drift = Drift(random.Random(1), sigma=2.0, correlation_s=1.0, dt=0.1)
    assert statistics.pstdev(drift.next() for _ in range(50_000)) == pytest.approx(2.0, rel=0.1)
