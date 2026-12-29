"""What a simulator says about one vehicle at one instant.

This is the only thing the rest of the package knows about a simulator. SUMO fills it in today;
Webots or CARLA can do the same without any change to the vehicle model or to the writers.
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class VehicleState:
    """Position and motion of a vehicle. Plain SI units; angles in degrees."""

    time_s: float  # simulated time
    latitude: float  # WGS 84
    longitude: float  # WGS 84
    heading_deg: float  # 0 = north, clockwise
    speed_mps: float
    accel_mps2: float  # along the vehicle, positive forwards
    turn_left: bool = False
    turn_right: bool = False
    trip: int = 0  # how many trips it has finished
