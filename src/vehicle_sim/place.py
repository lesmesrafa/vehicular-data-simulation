"""A real place in three dimensions: streets, houses, trees, street lamps and traffic lights.

Metres from the origin of the place: x east, y north, z up. The map data comes from
OpenStreetMap by way of Overture Maps; ``tools/make_place.py`` prepares it.
"""

import gzip
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sumolib

from vehicle_sim import textures
from vehicle_sim.model3d import Material, Part, loose
from vehicle_sim.sumo import PLACES

KERB_M = 0.12
SHADE = (0.4, 0.43, 0.5)  # what is left of the light where the sun does not reach
GROUND_FLOOR_M, BAY_M = 4.0, 3.2
# The colours of the plaster, as shares of red, green and blue.
PLASTER = ((0.96, 0.90, 0.76), (0.93, 0.80, 0.58), (0.95, 0.94, 0.90), (0.86, 0.72, 0.62),
           (0.80, 0.84, 0.76), (0.90, 0.84, 0.72))  # fmt: skip
# The lamps of a traffic light: their height above the ground and how far ahead of the pole.
LAMP_HEIGHTS = {"red": 3.2, "yellow": 2.9, "green": 2.6}
LAMP_AHEAD_M = 0.2
LAMPS = {"r": "red", "u": "yellow", "y": "yellow", "g": "green", "G": "green"}


@dataclass(frozen=True, slots=True)
class Building:
    eaves_m: float
    floors: int
    rings: list[list[tuple[float, float]]]  # its walls, with the house on the left


@dataclass(frozen=True, slots=True)
class TrafficLight:
    """The lamps for the vehicles that come to a crossing on one street."""

    light: str
    number: int  # which letter of the light's state is about this street
    x: float
    y: float
    yaw: float  # where it shines, radians, 0 = east, counterclockwise


@dataclass(frozen=True, slots=True)
class Place:
    data: dict
    buildings: list[Building]
    traffic_lights: list[TrafficLight]

    def lamps(self, states: dict[str, str]) -> list[str | None]:
        """Which lamp is on in each traffic light. ``states`` come from SUMO: letters."""
        return [
            LAMPS.get(states.get(light.light, "")[light.number : light.number + 1])
            for light in self.traffic_lights
        ]


def load(name: str) -> Place:
    with gzip.open(PLACES / f"{name}.scene.json.gz", "rt") as file:
        data = json.load(file)
    lights, data["stop_lines"] = _traffic_lights(PLACES / f"{name}.net.xml.gz")
    buildings = [Building(b["eaves_m"], b["floors"], b["rings"]) for b in data["buildings"]]
    return Place(data, buildings, lights)


def _traffic_lights(network: Path) -> tuple[list[TrafficLight], list]:
    """One for each street that ends at lights, and the triangles of the white lines there."""
    lights, lines, seen = [], [], set()
    found = sumolib.net.readNet(str(network), withPrograms=True).getTrafficLights()
    for light in sorted(found, key=lambda light: light.getID()):
        for lane, _, number in sorted(light.getConnections(), key=lambda c: (c[0].getID(), c[2])):
            if lane.getID() in seen:  # several ways on: the first one stands for all
                continue
            seen.add(lane.getID())
            (ax, ay), (bx, by) = lane.getShape()[-2:]
            length = math.hypot(bx - ax, by - ay) or 1.0
            ux, uy = (bx - ax) / length, (by - ay) / length
            side = lane.getWidth() / 2 - 0.05
            corners = [
                (bx - ux * back - uy * left, by - uy * back + ux * left)
                for back, left in ((0.6, side), (0.6, -side), (0.1, -side), (0.1, side))
            ]
            lines += [corners[n] for n in (0, 1, 2, 0, 2, 3)]
            if lane.getIndex() == 0:  # the rightmost lane: the pole stands beside it
                right = lane.getWidth() / 2 + 0.9
                x, y = bx + uy * right, by - ux * right
                lights.append(TrafficLight(light.getID(), number, x, y, math.atan2(-uy, -ux)))
    return lights, lines


def parts(place: Place) -> list[Part]:
    """Everything that does not move, grouped by material."""
    data, slabs = place.data, textures.paving()
    paint = Material("paint", (0.92, 0.92, 0.9))
    return [
        *_grounds(data, slabs),
        _flat(paint, data["dashes"], 0.015, 1.0),
        _flat(paint, data["crossings"], 0.015, 1.0),
        _level(paint, data["stop_lines"], 0.015, 1.0),
        _kerbs(data["kerbs"]),
        _level(Material("flat roofs", picture=textures.flat_roof()), data["flats"], None, 6.0),
        _tiled(Material("tiles", picture=textures.roof_tiles(), roughness=0.8), data["tiles"]),
        *_walls(place.buildings),
        *_trees(data["trees"]),
        *_lamps(data["lamps"]),
        *_poles(place.traffic_lights),
    ]


# Ground and roofs


def _grounds(data: dict, slabs: bytes) -> list[Part]:
    """Streets, sidewalks, grass and yards, each in the sun and in the shade of the houses."""
    kinds = {
        "roads": (textures.asphalt(), (1.0, 1.0, 1.0), 0.0, 8.0),
        "sidewalks": (slabs, (1.0, 1.0, 1.0), KERB_M, 4.0),
        "paved": (slabs, (0.8, 0.78, 0.74), KERB_M, 4.0),
        "grass": (textures.grass(), (1.0, 1.0, 1.0), KERB_M, 6.0),
    }
    made = []
    for light, shade in (("sunny", (1.0, 1.0, 1.0)), ("shady", SHADE)):
        for kind, (picture, color, z, size) in kinds.items():
            tint = tuple(a * b for a, b in zip(color, shade, strict=True))
            made.append(
                _flat(Material(f"{light} {kind}", tint, picture), data[light][kind], z, size)
            )
    return made


def _flat(material: Material, mesh: dict, z: float, size: float) -> Part:
    points = np.array(mesh["points"], float).reshape(-1, 2)
    return _level(material, points[mesh["triangles"]], z, size)


def _level(material: Material, points, z: float | None, size: float) -> Part:
    """Seen from above, with a picture of ``size`` metres. ``z`` None: the points have it."""
    points = np.array(points, float).reshape(-1, 3 if z is None else 2)
    if z is not None:
        points = np.column_stack([points, np.full(len(points), z)])
    return loose(material, points, points[:, :2] / size)


def _tiled(material: Material, points) -> Part:
    """The rows of tiles run along the eaves of each side of the roof."""
    points = np.array(points, float).reshape(-1, 3, 3)
    normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    along = np.column_stack([-normals[:, 1], normals[:, 0], np.zeros(len(normals))])
    size = np.linalg.norm(along, axis=1, keepdims=True)
    along = np.where(size > 1e-3, along / np.maximum(size, 1e-9), [1.0, 0.0, 0.0])
    up = np.cross(normals, along)
    places = np.stack([np.einsum("tij,tj->ti", points, axis) for axis in (along, up)], axis=-1)
    return loose(material, points, places.reshape(-1, 2) / 2.4)


def _quads(a: np.ndarray, b: np.ndarray, low, high) -> np.ndarray:
    """Upright walls from ``a`` to ``b``, two triangles each, seen from the right of that way."""
    low, high = np.broadcast_to(low, len(a)), np.broadcast_to(high, len(a))
    corners = [np.column_stack([a, low]), np.column_stack([b, low]),
               np.column_stack([b, high]), np.column_stack([a, high])]  # fmt: skip
    return np.stack([corners[n] for n in (0, 1, 2, 0, 2, 3)], axis=1).reshape(-1, 3)


def _sides(rings: list) -> tuple[np.ndarray, np.ndarray]:
    """Where each side of the rings starts and ends."""
    starts = np.array([point for ring in rings for point in ring], float)
    ends = np.array([point for ring in rings for point in (*ring[1:], ring[0])], float)
    return starts, ends


def _kerbs(rings: list) -> Part:
    a, b = _sides(rings)
    # The street is on the left of its rings, so the other way round the kerb looks at it.
    points = _quads(b, a, 0.0, KERB_M)
    return loose(Material("kerbs", (0.62, 0.61, 0.58)), points, np.zeros((len(points), 2)))


# Houses


def _walls(buildings: list[Building]) -> list[Part]:
    """Whole windows only: as many as fit on each wall."""
    grouped: dict[tuple[str, int], tuple[list, list]] = {}
    pictures = {"ground": textures.ground_floor(), "upper": textures.upper_floors()}
    pick = random.Random(1)
    for building in buildings:
        color = pick.randrange(len(PLASTER))
        a, b = _sides(building.rings)
        bays = np.round(np.hypot(*(b - a).T) / BAY_M)
        start = np.array([pick.randrange(4) for _ in bays]) / 4 + 0.005
        # A wall too short for a window shows a strip of bare plaster.
        end = start + np.where(bays > 0, bays / 4 - 0.01, 0.03)
        levels = [("ground", 0.0, GROUND_FLOOR_M, 1.0)]
        if building.floors > 1:
            levels.append(("upper", GROUND_FLOOR_M, building.eaves_m, (building.floors - 1) / 2))
        for picture, low, high, repeats in levels:
            u = np.stack([start, end, end, start, end, start], axis=1)
            v = np.tile([0.0, 0.0, repeats, 0.0, repeats, repeats], (len(a), 1))
            points, places = grouped.setdefault((picture, color), ([], []))
            points.append(_quads(a, b, low, high))
            places.append(np.stack([u, v], axis=-1).reshape(-1, 2))
    return [
        loose(
            Material(f"{picture} floors {color}", PLASTER[color], pictures[picture]),
            np.vstack(points),
            np.vstack(places),
        )
        for (picture, color), (points, places) in sorted(grouped.items())
    ]


# Things that stand on the ground


def _tube(radius: float, low: float, high: float, sides: int = 6) -> np.ndarray:
    """An upright pole without ends."""
    turn = np.arange(sides + 1) * 2 * math.pi / sides
    ring = np.column_stack([np.cos(turn), np.sin(turn)]) * radius
    return _quads(ring[:-1], ring[1:], low, high)


def _box(middle: tuple, size: tuple) -> np.ndarray:
    x, y, z = (side / 2 for side in size)
    ring = np.array([(-x, -y), (x, -y), (x, y), (-x, y)])
    around = _quads(ring, np.roll(ring, -1, axis=0), -z, z)
    top = np.array([(*ring[n], z) for n in (0, 1, 2, 0, 2, 3)])
    bottom = np.array([(*ring[n], -z) for n in (0, 2, 1, 0, 3, 2)])
    return np.vstack([around, top, bottom]) + np.array(middle)


def _put(points: np.ndarray, x: float, y: float, yaw: float) -> np.ndarray:
    cos, sin = math.cos(yaw), math.sin(yaw)
    return points @ np.array([[cos, sin, 0], [-sin, cos, 0], [0, 0, 1]]) + np.array([x, y, 0.0])


def _plain(material: Material, pieces: list[np.ndarray]) -> list[Part]:
    if not pieces:
        return []
    points = np.vstack(pieces)
    return [loose(material, points, np.zeros((len(points), 2)))]


def _ball() -> tuple[np.ndarray, np.ndarray]:
    """80 triangles one metre from the origin: points and corners."""
    g = (1 + 5**0.5) / 2
    corners = [(-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g),
               (0, -1, -g), (0, 1, -g), (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1)]  # fmt: skip
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
             (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
             (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]  # fmt: skip
    points = [np.array(corner) / math.hypot(1, g) for corner in corners]
    halves: dict[tuple[int, int], int] = {}

    def half(a: int, b: int) -> int:
        key = (min(a, b), max(a, b))
        if key not in halves:
            point = points[a] + points[b]
            points.append(point / np.linalg.norm(point))
            halves[key] = len(points) - 1
        return halves[key]

    finer = []
    for a, b, c in faces:
        ab, bc, ca = half(a, b), half(b, c), half(c, a)
        finer += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
    return np.array(points), np.array(finer)


def _trees(trees: list) -> list[Part]:
    """A trunk, and a crown of a few uneven balls of leaves."""
    if not trees:
        return []
    ball, faces = _ball()
    noise = np.random.default_rng(1)
    trunks, points = [], []
    for x, y, height in trees:
        trunks.append(_tube(0.09 + height * 0.012, 0.0, height * 0.5) + np.array([x, y, 0.0]))
        size = height * 0.24
        for number in range(3):
            away = size * 0.7 if number else 0.0
            up = noise.uniform(0.52, 0.68) if number else 0.74
            turn = noise.uniform(0, 2 * math.pi)
            middle = (x + away * math.cos(turn), y + away * math.sin(turn), height * up)
            uneven = noise.uniform(0.82, 1.15, (len(ball), 1))
            points.append(ball * size * uneven + np.array(middle))
    balls = len(points)
    points = np.vstack(points)
    corners = np.concatenate([faces + n * len(ball) for n in range(balls)])
    places = np.column_stack([points[:, 0] + points[:, 1], points[:, 2] + points[:, 1] / 2]) / 3
    leaves = Material("leaves", picture=textures.leaves(), roughness=1.0)
    crowns = Part(leaves, points, np.tile(ball, (balls, 1)), places, corners)
    return [crowns, *_plain(Material("trunks", (0.32, 0.25, 0.19)), trunks)]


def _lamps(lamps: list) -> list[Part]:
    lamp = np.vstack([_tube(0.07, 0.0, 6.0), _box((0.7, 0, 6.0), (1.5, 0.07, 0.07)),
                      _box((1.4, 0, 5.95), (0.6, 0.24, 0.12))])  # fmt: skip
    pieces = [_put(lamp, x, y, yaw) for x, y, yaw in lamps]
    return _plain(Material("street lamps", (0.3, 0.32, 0.33), roughness=0.5), pieces)


def _poles(lights: list[TrafficLight]) -> list[Part]:
    pole = np.vstack([_tube(0.06, 0.0, 3.4), _box((0.09, 0, 2.9), (0.18, 0.34, 1.0))])
    pieces = [_put(pole, light.x, light.y, light.yaw) for light in lights]
    return _plain(Material("traffic lights", (0.07, 0.08, 0.08), roughness=0.6), pieces)
