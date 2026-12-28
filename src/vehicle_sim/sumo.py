"""Traffic from SUMO: a grid of streets and vehicles that never stop driving around it."""

import contextlib
import random
import subprocess
import sys
import xml.etree.ElementTree as ET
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
SIGNAL_RIGHT, SIGNAL_LEFT = 1, 2  # bits of SUMO's vehicle signals
WATCHED = [tc.VAR_POSITION, tc.VAR_ANGLE, tc.VAR_SPEED, tc.VAR_ACCELERATION, tc.VAR_SIGNALS]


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
    # Where on Earth the made-up grid is laid.
    origin: LocalOrigin = LocalOrigin(40.4168, -3.7038)
    altitude_m: float = 650.0

    @property
    def settle_s(self) -> float:
        """Time for every vehicle to enter the network and get moving."""
        return 10.0 + self.vehicles * 0.5


def vehicle_name(number: int) -> str:
    return f"car-{number}"


def build(scenario: Scenario, folder: Path) -> tuple[Path, Path]:
    """Write the network and the routes; returns both files."""
    folder.mkdir(parents=True, exist_ok=True)
    network, routes = folder / "network.net.xml", folder / "routes.rou.xml"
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
    _write_routes(scenario, network, routes)
    return network, routes


def _write_routes(scenario: Scenario, network: Path, target: Path) -> None:
    edges = sorted(sumolib.net.readNet(str(network)).getEdges(), key=lambda edge: edge.getID())
    pick = random.Random(scenario.seed)
    # Longer than anyone can drive, so that no vehicle arrives before the end.
    length_m = (scenario.settle_s + scenario.seconds) * SPEED_LIMIT_MPS * 1.3 + 500.0
    root = ET.Element("routes")
    ET.SubElement(root, "vType", id="car", accel="2.0", decel="4.0", sigma="0.4",
                  speedFactor="normc(1,0.08,0.8,1.15)")  # fmt: skip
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


def drive(scenario: Scenario, folder: Path) -> Iterator[dict[str, VehicleState]]:
    """Run the traffic; yields the state of every vehicle, step by step.

    The first step is given once all vehicles are on the road, with time zero, and the last
    one ``scenario.seconds`` later. A vehicle that goes missing in between is an error.
    """
    network, routes = build(scenario, folder)
    command = [
        _binary("sumo"), "--net-file", str(network), "--route-files", str(routes),
        "--step-length", str(scenario.step_s), "--step-method.ballistic", "true",
        "--lanechange.duration", "3", "--time-to-teleport", "-1",
        "--seed", str(scenario.seed), "--no-step-log", "true", "--no-warnings", "true",
    ]  # fmt: skip
    label = f"vehicle-sim-{id(scenario)}"
    with contextlib.redirect_stdout(None):  # traci prints while it waits for SUMO
        traci.start(command, label=label)
    connection = traci.getConnection(label)
    try:
        projected = sumolib.net.readNet(str(network)).hasGeoProj()
        settle_steps = round(scenario.settle_s / scenario.step_s)
        for step in range(settle_steps + round(scenario.seconds / scenario.step_s) + 1):
            connection.simulationStep()
            for name in connection.simulation.getDepartedIDList():
                connection.vehicle.subscribe(name, WATCHED)
            if step < settle_steps:
                continue
            seen = connection.vehicle.getAllSubscriptionResults()
            if len(seen) != scenario.vehicles:
                raise RuntimeError(f"{len(seen)} of {scenario.vehicles} vehicles are on the road")
            time_s = (step - settle_steps) * scenario.step_s
            states = {}
            for name, values in seen.items():
                x, y = values[tc.VAR_POSITION]
                if projected:
                    longitude, latitude = connection.simulation.convertGeo(x, y)
                else:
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
                )
            yield states
    finally:
        connection.close()
