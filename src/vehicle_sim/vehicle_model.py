"""The signals of a vehicle, worked out from its motion.

A traffic simulator says where a vehicle is and how fast it goes, a few times a second. It knows
nothing of pedals or steering wheels. This model works those out with simple vehicle dynamics and
gives every signal at the rate of the vehicle's network.

The model only looks at the past, so it can run on a live simulation as well as on a recorded
one. The price is a short delay (about ``2 * RESPONSE_S``) in the signals that come from the
heading and the acceleration.

The values are plausible, not measured: ``VehicleParameters`` describes a generic mid-size car.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass

from vehicle_sim.state import VehicleState

GRAVITY = 9.81
AIR_DENSITY = 1.2
RATE_HZ = 100  # how often the model gives its signals
RESPONSE_S = 0.15  # smooths the steps of the traffic simulator
SLOWEST_TURN_MPS = 1.0  # below this speed the steering wheel keeps its position


@dataclass(frozen=True, slots=True)
class VehicleParameters:
    mass_kg: float = 1600.0
    wheelbase_m: float = 2.7
    steering_ratio: float = 15.5  # degrees of steering wheel per degree of road wheel
    steering_lock_deg: float = 540.0  # the steering wheel turns no further
    understeer: float = 0.0025  # rad per m/s2 of lateral acceleration
    drag_area_m2: float = 0.65  # drag coefficient times frontal area
    rolling_resistance: float = 0.012
    peak_force_n: float = 6500.0
    peak_power_w: float = 110_000.0
    engine_braking_mps2: float = 0.4  # deceleration with both pedals released
    brake_kpa_per_mps2: float = 1000.0  # brake pressure per m/s2 of deceleration
    hold_brake_kpa: float = 800.0  # the driver keeps the brake pressed when stopped


@dataclass(frozen=True, slots=True)
class Signals:
    """Every signal of the vehicle at one instant.

    Turning left is negative for the steering wheel and for the yaw rate, as in the recorded
    dataset this format comes from. VSS (ISO 8855) uses the opposite sign.
    """

    time_s: float
    speed_kmh: float
    accel_mps2: float  # along the vehicle, positive forwards
    accelerator_percent: float
    brake_kpa: float
    steering_deg: float
    steering_speed_dps: float
    yaw_rate_dps: float
    latitude: float
    longitude: float
    heading_deg: float
    turn_left: bool
    turn_right: bool


def shortest_turn(from_deg: float, to_deg: float) -> float:
    """The turn between two headings, from -180 to 180 degrees; positive is clockwise."""
    return (to_deg - from_deg + 180.0) % 360.0 - 180.0


class Follower:
    """Follows a value smoothly, without overshoot, and knows how fast it is changing."""

    def __init__(self, value: float, response_s: float):
        self.value, self.rate, self._response_s = value, 0.0, response_s

    def follow(self, target: float, dt: float) -> float:
        # Exact solution of a critically damped spring over dt, so any dt is stable.
        w = 1.0 / self._response_s
        decay = math.exp(-w * dt)
        error = self.value - target
        slope = (self.rate + w * error) * dt
        self.rate = (self.rate - w * slope) * decay
        self.value = target + (error + slope) * decay
        return self.value


class VehicleModel:
    """Turns the states of one vehicle into its signals.

    Feed the states in order with :meth:`advance`; each call yields the samples between the
    state before and this one.
    """

    def __init__(self, parameters: VehicleParameters | None = None, rate_hz: int = RATE_HZ):
        self.parameters = parameters or VehicleParameters()
        self.rate_hz = rate_hz
        self._before: VehicleState | None = None

    def _start(self, state: VehicleState) -> None:
        self._first_s = state.time_s
        self._count = 0
        self._course = state.heading_deg  # not wrapped at 360, so that it can be followed
        self._heading = Follower(state.heading_deg, RESPONSE_S)
        self._accel = Follower(state.accel_mps2, RESPONSE_S)
        self._steering = Follower(0.0, RESPONSE_S)

    def advance(self, state: VehicleState) -> Iterator[Signals]:
        before = self._before
        self._before = state
        if before is None:
            self._start(state)
            return
        span = state.time_s - before.time_s
        if span <= 0:
            raise ValueError(f"states must move forward in time: {before.time_s}, {state.time_s}")
        turn = shortest_turn(before.heading_deg, state.heading_deg)
        while True:
            # Times come from a counter: adding up 0.01 would drift.
            time_s = self._first_s + self._count / self.rate_hz
            share = (time_s - before.time_s) / span
            if share >= 1.0 - 1e-9:
                break
            share = max(share, 0.0)
            self._count += 1
            yield self._sample(time_s, before, state, share, self._course + turn * share)
        self._course += turn

    def _sample(
        self, time_s: float, a: VehicleState, b: VehicleState, share: float, course: float
    ) -> Signals:
        dt = 1.0 / self.rate_hz
        speed = a.speed_mps + (b.speed_mps - a.speed_mps) * share
        self._heading.follow(course, dt)
        yaw_rate = self._heading.rate
        accel = self._accel.follow(b.accel_mps2, dt)
        if speed >= SLOWEST_TURN_MPS:
            self._steering.follow(self._steering_for(speed, yaw_rate), dt)
        else:
            self._steering.follow(self._steering.value, dt)
        accelerator, brake = self._pedals_for(speed, accel)
        return Signals(
            time_s=time_s,
            speed_kmh=speed * 3.6,
            accel_mps2=accel,
            accelerator_percent=accelerator,
            brake_kpa=brake,
            steering_deg=self._steering.value,
            steering_speed_dps=self._steering.rate,
            yaw_rate_dps=yaw_rate,
            latitude=a.latitude + (b.latitude - a.latitude) * share,
            longitude=a.longitude + (b.longitude - a.longitude) * share,
            heading_deg=self._heading.value % 360.0,
            turn_left=a.turn_left,
            turn_right=a.turn_right,
        )

    def _steering_for(self, speed: float, yaw_rate_dps: float) -> float:
        """Angle of the steering wheel for a turn: the bicycle model with understeer."""
        p = self.parameters
        yaw_rate = math.radians(yaw_rate_dps)
        road_wheel = math.atan(p.wheelbase_m * yaw_rate / speed) + p.understeer * yaw_rate * speed
        wheel = math.degrees(road_wheel) * p.steering_ratio
        return max(-p.steering_lock_deg, min(p.steering_lock_deg, wheel))

    def _pedals_for(self, speed: float, accel: float) -> tuple[float, float]:
        """Accelerator (percent) and brake pressure (kPa). Never both at once."""
        p = self.parameters
        if speed < 0.1 and accel < 0.1:
            return 0.0, p.hold_brake_kpa
        resistance = (
            0.5 * AIR_DENSITY * p.drag_area_m2 * speed**2 / p.mass_kg
            + p.rolling_resistance * GRAVITY
        )
        wanted = accel + resistance  # what engine or brakes must add, in m/s2
        coasting = -p.engine_braking_mps2
        if wanted >= coasting:
            most = min(p.peak_force_n, p.peak_power_w / max(speed, 0.1)) / p.mass_kg
            return min(100.0, 100.0 * (wanted - coasting) / (most - coasting)), 0.0
        return 0.0, (coasting - wanted) * p.brake_kpa_per_mps2
