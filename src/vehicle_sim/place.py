"""A real place in three dimensions: streets, buildings and where the traffic lights stand.

Metres from the origin of the place: x east, y north, z up. The map data comes from
OpenStreetMap by way of Overture Maps; ``tools/make_place.py`` prepares it.
"""

import gzip
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import sumolib

from vehicle_sim.sumo import PLACES

Point = tuple[float, float, float]


@dataclass(slots=True)
class Mesh:
    points: list[Point] = field(default_factory=list)
    triangles: list[int] = field(default_factory=list)  # three positions in ``points`` each

    def add(self, points: list[Point], triangles: list[int]) -> None:
        first = len(self.points)
        self.points += points
        self.triangles += [first + corner for corner in triangles]


@dataclass(frozen=True, slots=True)
class Building:
    height_m: float
    outline: list[tuple[float, float]]  # counterclockwise, the first point not repeated
    roof: list[int]  # three positions in ``outline`` for each triangle


@dataclass(frozen=True, slots=True)
class StopLine:
    """Where one lane waits for a traffic light."""

    light: str
    number: int  # which letter of the light's state is about this lane
    ends: tuple[Point, Point]


@dataclass(frozen=True, slots=True)
class Place:
    roads: Mesh
    dashes: Mesh
    buildings: list[Building]
    stop_lines: list[StopLine]


def load(name: str) -> Place:
    with gzip.open(PLACES / f"{name}.scene.json.gz", "rt") as file:
        data = json.load(file)
    return Place(
        roads=_flat(data["roads"], 0.0),
        dashes=_flat(data["dashes"], 0.02),
        buildings=[
            Building(b["height_m"], [(x, y) for x, y in b["outline"]], b["roof"])
            for b in data["buildings"]
        ],
        stop_lines=_stop_lines(PLACES / f"{name}.net.xml.gz"),
    )


def _flat(mesh: dict, z: float) -> Mesh:
    return Mesh([(x, y, z) for x, y in mesh["points"]], mesh["triangles"])


def _stop_lines(network: Path) -> list[StopLine]:
    found: dict[str, StopLine] = {}
    for light in sumolib.net.readNet(str(network), withPrograms=True).getTrafficLights():
        for lane, _, number in light.getConnections():
            if lane.getID() in found:  # a lane with several ways on: the first one stands for it
                continue
            (ax, ay), (bx, by) = lane.getShape()[-2:]
            length = math.hypot(bx - ax, by - ay) or 1.0
            side = lane.getWidth() / 2 - 0.2
            dx, dy = -(by - ay) / length * side, (bx - ax) / length * side
            found[lane.getID()] = StopLine(
                light.getID(), number, ((bx + dx, by + dy, 0.05), (bx - dx, by - dy, 0.05))
            )
    return [found[lane] for lane in sorted(found)]


def walls(building: Building) -> tuple[Mesh, list[tuple[float, float]]]:
    """The walls, seen from outside, and how far along the wall and up each corner is."""
    mesh, along = Mesh(), []
    corners = building.outline
    for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1], strict=True):
        length, top = math.hypot(bx - ax, by - ay), building.height_m
        mesh.add([(ax, ay, 0.0), (bx, by, 0.0), (bx, by, top), (ax, ay, top)], [0, 1, 2, 0, 2, 3])
        along += [(0.0, 0.0), (length, 0.0), (length, top), (0.0, top)]
    return mesh, along


def roof(building: Building) -> Mesh:
    return Mesh([(x, y, building.height_m) for x, y in building.outline], building.roof)
