import math

import pytest

from vehicle_sim.state import VehicleState
from vehicle_sim.vehicle_model import VehicleModel, shortest_turn


def run(speed, accel=lambda t: 0.0, heading=lambda t: 0.0, seconds=10.0, step=0.05, **state):
    model = VehicleModel()
    samples = []
    for i in range(round(seconds / step) + 1):
        t = i * step
        motion = VehicleState(t, 40.0, -3.0, heading(t) % 360, speed(t), accel(t), **state)
        samples += model.advance(motion)
    return samples


def test_gives_a_sample_every_ten_milliseconds():
    samples = run(lambda t: 10.0, seconds=2.0)
    assert [round(s.time_s, 6) for s in samples] == [round(i / 100, 6) for i in range(200)]


def test_steady_speed_needs_a_little_accelerator_and_no_brake():
    last = run(lambda t: 13.9)[-1]
    assert last.speed_kmh == pytest.approx(50.04)
    assert 0 < last.accelerator_percent < 30
    assert last.brake_kpa == 0


def test_braking_releases_the_accelerator():
    last = run(lambda t: 30 - 3 * t, lambda t: -3.0, seconds=5.0)[-1]
    assert last.accelerator_percent == 0
    assert 2000 < last.brake_kpa < 3000


def test_a_stopped_vehicle_holds_the_brake():
    last = run(lambda t: 0.0)[-1]
    assert (last.speed_kmh, last.accelerator_percent) == (0, 0)
    assert last.brake_kpa > 0


@pytest.mark.parametrize("direction", [1, -1])
def test_a_steady_turn_through_north(direction):
    # 10 m/s and 20 degrees/s; negative is to the left.
    last = run(lambda t: 10.0, heading=lambda t: 300 + direction * 20 * t)[-1]
    assert last.yaw_rate_dps == pytest.approx(direction * 20, abs=0.01)
    radius = 10 / math.radians(20)
    geometric = math.degrees(math.atan(2.7 / radius)) * 15.5
    assert last.steering_deg * direction > geometric  # understeer asks for a bit more
    assert last.steering_deg * direction < geometric * 1.3
    assert last.steering_speed_dps == pytest.approx(0, abs=0.1)


def test_steering_speed_is_the_change_of_the_angle():
    samples = run(lambda t: 10.0, heading=lambda t: 15 * math.sin(t))
    for a, b in zip(samples[100:], samples[101:], strict=False):
        change = (b.steering_deg - a.steering_deg) * 100
        assert change == pytest.approx((a.steering_speed_dps + b.steering_speed_dps) / 2, abs=1.0)


def test_shortest_turn_crosses_north():
    assert shortest_turn(350, 10) == 20
    assert shortest_turn(10, 350) == -20


def test_time_must_move_forward():
    model = VehicleModel()
    state = VehicleState(1.0, 0, 0, 0, 0, 0)
    list(model.advance(state))
    with pytest.raises(ValueError):
        list(model.advance(state))
