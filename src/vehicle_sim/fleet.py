"""Every vehicle of the fleet, step by step: signals, GPS and IMU."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

from vehicle_sim.sensors import Gps, GpsFix, Imu, ImuSample
from vehicle_sim.state import VehicleState
from vehicle_sim.vehicle_model import RATE_HZ, Signals, VehicleModel


@dataclass(slots=True)
class Batch:
    """What one vehicle produced during one step of the traffic."""

    signals: list[Signals] = field(default_factory=list)
    imu: list[ImuSample] = field(default_factory=list)
    gps: list[GpsFix] = field(default_factory=list)
    trip: int = 0  # how many trips the vehicle has finished

    @property
    def values(self) -> int:
        """How many numbers there are in the batch (times not counted)."""
        return 11 * len(self.signals) + 6 * len(self.imu) + 6 * len(self.gps)


class Vehicle:
    def __init__(self, name: str, seed: int, altitude_m: float):
        self.name = name
        self._model = VehicleModel()
        self._gps = Gps(f"{seed}/{name}/gps", altitude_m)
        self._imu = Imu(f"{seed}/{name}/imu", RATE_HZ)
        self._samples = 0

    def advance(self, state: VehicleState) -> Batch:
        batch = Batch(trip=state.trip)
        for signals in self._model.advance(state):
            batch.signals.append(signals)
            batch.imu.append(self._imu.measure(signals))
            if self._samples % (RATE_HZ // self._gps.rate_hz) == 0:
                batch.gps.append(self._gps.measure(signals))
            self._samples += 1
        return batch


def run(
    steps: Iterable[dict[str, VehicleState]], seed: int, altitude_m: float
) -> Iterator[tuple[float, dict[str, Batch]]]:
    """The batches of every vehicle for each step, with the time the step ends at."""
    vehicles: dict[str, Vehicle] = {}
    for states in steps:
        batches = {}
        for name, state in states.items():
            if name not in vehicles:
                vehicles[name] = Vehicle(name, seed, altitude_m)
            batches[name] = vehicles[name].advance(state)
        yield next(iter(states.values())).time_s, batches
