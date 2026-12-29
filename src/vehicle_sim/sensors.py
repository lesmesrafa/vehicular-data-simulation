"""GPS and IMU of a vehicle: its true motion, plus the errors a real sensor adds.

The errors are those of ordinary automotive parts, not of a given product. Every vehicle has its
own, and the same seed gives the same errors.

The IMU uses the axes of ISO 8855, like VSS: x forwards, y to the left, z up. Turning left is
therefore a positive ``gyro_z_dps``, the opposite of ``Signals.yaw_rate_dps``.
"""

import math
import random
from dataclasses import dataclass

from vehicle_sim.geo import LocalOrigin
from vehicle_sim.vehicle_model import GRAVITY, Signals


@dataclass(frozen=True, slots=True)
class GpsFix:
    time_s: float
    latitude: float
    longitude: float
    altitude_m: float
    course_deg: float  # 0 = north, clockwise
    speed_kmh: float
    accuracy_m: float  # horizontal, one standard deviation


@dataclass(frozen=True, slots=True)
class ImuSample:
    """What the sensor feels: standing still, ``accel_z_mps2`` is gravity."""

    time_s: float
    accel_x_mps2: float
    accel_y_mps2: float
    accel_z_mps2: float
    gyro_x_dps: float
    gyro_y_dps: float
    gyro_z_dps: float


class Drift:
    """An error that wanders slowly around zero (first-order Gauss-Markov process)."""

    def __init__(self, noise: random.Random, sigma: float, correlation_s: float, dt: float):
        self._noise = noise
        self._keep = math.exp(-dt / correlation_s)
        self._step = sigma * math.sqrt(1.0 - self._keep**2)
        self.value = noise.gauss(0.0, sigma)

    def next(self) -> float:
        self.value = self.value * self._keep + self._noise.gauss(0.0, self._step)
        return self.value


class Gps:
    DRIFT_M, DRIFT_S = 1.5, 60.0  # satellites and atmosphere: slow
    NOISE_M = 0.3  # receiver: new in every fix
    SPEED_NOISE_KMH = 0.2
    COURSE_NOISE_DEG = 0.5
    SLOWEST_COURSE_KMH = 3.0  # below this a receiver cannot tell the course and keeps the last

    def __init__(self, seed: str, altitude_m: float, rate_hz: int = 10):
        self.rate_hz = rate_hz
        self._noise = random.Random(seed)
        self._altitude_m = altitude_m
        dt = 1.0 / rate_hz
        self._east = Drift(self._noise, self.DRIFT_M, self.DRIFT_S, dt)
        self._north = Drift(self._noise, self.DRIFT_M, self.DRIFT_S, dt)
        self._up = Drift(self._noise, 2 * self.DRIFT_M, self.DRIFT_S, dt)
        self._course: float | None = None

    def measure(self, truth: Signals) -> GpsFix:
        gauss = self._noise.gauss
        east = self._east.next() + gauss(0.0, self.NOISE_M)
        north = self._north.next() + gauss(0.0, self.NOISE_M)
        latitude, longitude = LocalOrigin(truth.latitude, truth.longitude).to_geo(east, north)
        if self._course is None or truth.speed_kmh >= self.SLOWEST_COURSE_KMH:
            self._course = (truth.heading_deg + gauss(0.0, self.COURSE_NOISE_DEG)) % 360.0
        return GpsFix(
            time_s=truth.time_s,
            latitude=latitude,
            longitude=longitude,
            altitude_m=self._altitude_m + self._up.next() + gauss(0.0, 2 * self.NOISE_M),
            course_deg=self._course,
            speed_kmh=max(0.0, truth.speed_kmh + gauss(0.0, self.SPEED_NOISE_KMH)),
            accuracy_m=math.hypot(self.DRIFT_M, self.NOISE_M),
        )


class Imu:
    ACCEL_NOISE, ACCEL_BIAS = 0.03, 0.05  # m/s2
    GYRO_NOISE, GYRO_BIAS = 0.05, 0.1  # degrees/s
    BIAS_S = 300.0

    def __init__(self, seed: str, rate_hz: int = 100):
        self.rate_hz = rate_hz
        self._noise = random.Random(seed)
        dt = 1.0 / rate_hz
        self._accel = [Drift(self._noise, self.ACCEL_BIAS, self.BIAS_S, dt) for _ in range(3)]
        self._gyro = [Drift(self._noise, self.GYRO_BIAS, self.BIAS_S, dt) for _ in range(3)]

    def measure(self, truth: Signals) -> ImuSample:
        # The roads are flat and the car body does not lean, so gravity stays on z.
        left = -truth.speed_kmh / 3.6 * math.radians(truth.yaw_rate_dps)
        gauss = self._noise.gauss
        ax, ay, az = (d.next() + gauss(0.0, self.ACCEL_NOISE) for d in self._accel)
        gx, gy, gz = (d.next() + gauss(0.0, self.GYRO_NOISE) for d in self._gyro)
        return ImuSample(
            time_s=truth.time_s,
            accel_x_mps2=truth.accel_mps2 + ax,
            accel_y_mps2=left + ay,
            accel_z_mps2=GRAVITY + az,
            gyro_x_dps=gx,
            gyro_y_dps=gy,
            gyro_z_dps=gz - truth.yaw_rate_dps,
        )
