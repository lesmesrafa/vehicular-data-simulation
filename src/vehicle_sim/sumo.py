"""Traffic from SUMO.

On a real place (``Scenario.place``) every vehicle makes trips: it takes the fastest way to a
destination, parks there for a while and goes on to the next one. Without a place, the streets
are a made-up grid and the vehicles turn at random.
"""

import contextlib
import gzip
import json
import random
import subprocess
import sys
import xml.etree.ElementTree as ET
from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import sumo
import sumolib
import traci
import traci.constants as tc

from vehicle_sim.geo import LocalOrigin
from vehicle_sim.state import VehicleState

SPEED_LIMIT_MPS = 13.89  # 50 km/h
TURN_LIMIT_MPS2 = 2.0  # sideways acceleration drivers accept in a corner
CORNER_RADIUS_M = 10.0
CAR_LENGTH_M = 4.6
SIGNAL_RIGHT, SIGNAL_LEFT = 1, 2  # bits of SUMO's vehicle signals
WATCHED = [tc.VAR_POSITION, tc.VAR_ANGLE, tc.VAR_SPEED, tc.VAR_ACCELERATION, tc.VAR_SIGNALS,
           tc.VAR_ROUTE_INDEX]  # fmt: skip
PLACES = Path(__file__).parent / "places"
SHORTEST_TRIP_M = 600.0
PARKED_S = (15.0, 40.0)


def _binary(name: str) -> str:
    suffix = ".exe" if sys.platform == "win32" else ""
    return str(Path(sumo.SUMO_HOME) / "bin" / (name + suffix))


@dataclass(frozen=True, slots=True)
class Scenario:
    """A road network and its traffic, always the same for the same settings."""

    vehicles: int = 1
    seconds: float = 60.0
    seed: int = 1
    blocks: int = 8  # crossings per side of the grid
    block_m: float = 200.0
    step_s: float = 0.05
    # Where on Earth x = y = 0 is.
    origin: LocalOrigin = LocalOrigin(40.4168, -3.7038)
    altitude_m: float = 650.0
    place: str | None = None  # a real place from the folder "places"; None: the grid

    @property
    def settle_s(self) -> float:
        """Time for every vehicle to enter the network and get moving."""
        return 10.0 + self.vehicles * 0.5


def on_place(name: str, **settings) -> Scenario:
    """A scenario on the streets of a real place."""
    with gzip.open(PLACES / f"{name}.scene.json.gz", "rt") as file:
        data = json.load(file)
    origin, altitude_m = LocalOrigin(*data["origin"]), data["altitude_m"]
    return Scenario(place=name, origin=origin, altitude_m=altitude_m, **settings)


@dataclass(frozen=True, slots=True)
class Trip:
    """From where the vehicle is to a destination."""

    street: str  # of the destination
    path: list[tuple[float, float]]  # metres east and north of the origin
    last_edge: int  # its position in the whole route of the vehicle


def vehicle_name(number: int) -> str:
    return f"car-{number}"


def _make_grid(scenario: Scenario, network: Path) -> None:
    command = [
        _binary("netgenerate"), "--grid",
        "--grid.number", str(scenario.blocks), "--grid.length", str(scenario.block_m),
        "--default.lanenumber", "2", "--default.speed", str(SPEED_LIMIT_MPS),
        "--default.junctions.radius", str(CORNER_RADIUS_M),
        "--junctions.limit-turn-speed", str(TURN_LIMIT_MPS2),
        "--default-junction-type", "traffic_light", "--no-turnarounds", "true",
        "--seed", str(scenario.seed), "--output-file", str(network),
    ]  # fmt: skip
    made = subprocess.run(command, capture_output=True, text=True, check=False)
    if made.returncode != 0:
        raise RuntimeError(f"netgenerate failed: {made.stderr.strip()}")


def _street(edge) -> str:
    return edge.getName() or "an unnamed street"


def _plan_trips(scenario: Scenario, net, number: int) -> tuple[list, list[Trip], list[float]]:
    """The whole route of a vehicle, its trips, and how long it parks after each one."""
    pick = random.Random(f"{scenario.seed}/{vehicle_name(number)}/trips")
    ends = sorted(
        (e for e in net.getEdges() if e.allows("passenger") and e.getLength() > 40.0),
        key=lambda e: e.getID(),
    )
    needed_s = scenario.settle_s + scenario.seconds
    route, trips, parked = [], [], []
    planned_s, tries = 0.0, 0
    while planned_s < needed_s:
        tries += 1
        if tries > 10_000:
            raise RuntimeError(f"no way out of {route[-1].getID() if route else 'anywhere'}")
        start = route[-1] if route else pick.choice(ends)
        end = pick.choice(ends)
        # From the destination there must be a way on.
        found, _ = net.getFastestPath(start, end, vClass="passenger")
        if not found or not net.getFastestPath(end, ends[0], vClass="passenger")[0]:
            continue
        if sum(e.getLength() for e in found) < SHORTEST_TRIP_M:
            continue
        new = found[1:] if route else found
        route += new
        path = [point for e in found for point in e.getShape()]
        trips.append(Trip(_street(end), path, len(route) - 1))
        parked.append(round(pick.uniform(*PARKED_S), 1))
        # Nobody goes faster than the limit, so this is less than it really takes.
        planned_s += sum(e.getLength() / e.getSpeed() for e in new) / 1.2 + parked[-1]
    return route, trips, parked


def _write_trips(scenario: Scenario, network: Path, target: Path) -> dict[str, list[Trip]]:
    net = sumolib.net.readNet(str(network))
    root = ET.Element("routes")
    _write_type(root)
    planned = {}
    for number in range(1, scenario.vehicles + 1):
        name = vehicle_name(number)
        route, planned[name], parked = _plan_trips(scenario, net, number)
        vehicle = ET.SubElement(root, "vehicle", id=name, type="car",
                                depart=f"{(number - 1) * 0.5:.2f}", departLane="best",
                                departSpeed="0")  # fmt: skip
        ET.SubElement(vehicle, "route", edges=" ".join(e.getID() for e in route))
        for trip, seconds in zip(planned[name], parked, strict=True):
            edge = route[trip.last_edge]
            ET.SubElement(vehicle, "stop", lane=f"{edge.getID()}_0",
                          endPos=f"{edge.getLength() * 0.6:.1f}", duration=str(seconds),
                          parking="true")  # fmt: skip
    ET.ElementTree(root).write(target, encoding="utf-8", xml_declaration=True)
    return planned


def _write_type(root: ET.Element) -> None:
    ET.SubElement(root, "vType", id="car", accel="2.0", decel="4.0", sigma="0.4",
                  length=str(CAR_LENGTH_M), speedFactor="normc(1,0.08,0.8,1.15)")  # fmt: skip


def _write_routes(scenario: Scenario, network: Path, target: Path) -> None:
    edges = sorted(sumolib.net.readNet(str(network)).getEdges(), key=lambda edge: edge.getID())
    pick = random.Random(scenario.seed)
    # Longer than anyone can drive, so that no vehicle arrives before the end.
    length_m = (scenario.settle_s + scenario.seconds) * SPEED_LIMIT_MPS * 1.3 + 500.0
    root = ET.Element("routes")
    _write_type(root)
    for number in range(1, scenario.vehicles + 1):
        edge = pick.choice(edges)
        route, driven = [edge.getID()], edge.getLength()
        while driven < length_m:
            edge = pick.choice(sorted(edge.getOutgoing(), key=lambda e: e.getID()))
            route.append(edge.getID())
            driven += edge.getLength()
        vehicle = ET.SubElement(root, "vehicle", id=vehicle_name(number), type="car",
                                depart=f"{(number - 1) * 0.5:.2f}", departLane="best",
                                departSpeed="0")  # fmt: skip
        ET.SubElement(vehicle, "route", edges=" ".join(route))
    ET.ElementTree(root).write(target, encoding="utf-8", xml_declaration=True)


class Traffic:
    """The traffic of a scenario, ready to be driven once with :meth:`drive`."""

    def __init__(self, scenario: Scenario, folder: Path):
        self.scenario = scenario
        folder.mkdir(parents=True, exist_ok=True)
        self._routes = folder / "routes.rou.xml"
        self.trips: dict[str, list[Trip]] = {}  # only on a real place
        self.lights: dict[str, str] = {}  # each traffic light now, in the letters of SUMO
        if scenario.place:
            self.network = PLACES / f"{scenario.place}.net.xml.gz"
            self.trips = _write_trips(scenario, self.network, self._routes)
        else:
            self.network = folder / "network.net.xml"
            _make_grid(scenario, self.network)
            _write_routes(scenario, self.network, self._routes)

    def drive(self) -> Iterator[dict[str, VehicleState]]:
        """Run the traffic; yields the state of every vehicle, step by step.

        The first step is given once all vehicles are on the road, with time zero, and the last
        one ``scenario.seconds`` later. A vehicle that goes missing in between is an error.
        """
        scenario = self.scenario
        last_edges = {name: [t.last_edge for t in trips] for name, trips in self.trips.items()}
        command = [
            _binary("sumo"), "--net-file", str(self.network), "--route-files", str(self._routes),
            "--step-length", str(scenario.step_s), "--step-method.ballistic", "true",
            "--lanechange.duration", "3", "--time-to-teleport", "-1",
            "--seed", str(scenario.seed), "--no-step-log", "true", "--no-warnings", "true",
        ]  # fmt: skip
        label = f"vehicle-sim-{id(scenario)}"
        with contextlib.redirect_stdout(None):  # traci prints while it waits for SUMO
            traci.start(command, label=label)
        connection = traci.getConnection(label)
        try:
            if scenario.place:
                for light in connection.trafficlight.getIDList():
                    connection.trafficlight.subscribe(light, [tc.TL_RED_YELLOW_GREEN_STATE])
            settle_steps = round(scenario.settle_s / scenario.step_s)
            for step in range(settle_steps + round(scenario.seconds / scenario.step_s) + 1):
                connection.simulationStep()
                for name in connection.simulation.getDepartedIDList():
                    connection.vehicle.subscribe(name, WATCHED)
                if step < settle_steps:
                    continue
                seen = connection.vehicle.getAllSubscriptionResults()
                if len(seen) != scenario.vehicles:
                    raise RuntimeError(f"only {len(seen)} of {scenario.vehicles} vehicles are left")
                time_s = (step - settle_steps) * scenario.step_s
                self.lights = {
                    light: values[tc.TL_RED_YELLOW_GREEN_STATE]
                    for light, values in connection.trafficlight.getAllSubscriptionResults().items()
                }
                states = {}
                for name, values in seen.items():
                    x, y = values[tc.VAR_POSITION]
                    latitude, longitude = scenario.origin.to_geo(x, y)
                    signals = values[tc.VAR_SIGNALS]
                    states[name] = VehicleState(
                        time_s=time_s,
                        latitude=latitude,
                        longitude=longitude,
                        heading_deg=values[tc.VAR_ANGLE],
                        speed_mps=max(0.0, values[tc.VAR_SPEED]),
                        accel_mps2=values[tc.VAR_ACCELERATION],
                        turn_left=bool(signals & SIGNAL_LEFT),
                        turn_right=bool(signals & SIGNAL_RIGHT),
                        trip=bisect_left(last_edges.get(name, ()), values[tc.VAR_ROUTE_INDEX]),
                    )
                yield states
        finally:
            connection.close()


def drive(scenario: Scenario, folder: Path) -> Iterator[dict[str, VehicleState]]:
    """The states of the traffic of a scenario, see :meth:`Traffic.drive`."""
    return Traffic(scenario, folder).drive()
