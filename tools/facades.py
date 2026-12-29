"""House fronts with depth for Unreal: a kit of a few pieces, and where each one goes.

A piece is one window or door wide. It is modelled once and shown tens of thousands of times,
which costs a graphics card little. Seen from the street, x goes right, and the wall is at y = 0.
"""

import math
import random
from dataclasses import dataclass, field

import numpy as np

from vehicle_sim.model3d import Material, Part, loose
from vehicle_sim.place import BAY_M, GROUND_FLOOR_M, PLASTER, Building

UPPER_M = 3.4  # height of the pieces for the upper floors, before they are stretched
DEEP_M = 0.22  # from the wall to the glass
MATERIALS = {
    "plaster": Material("facade plaster", (1.0, 1.0, 1.0)),  # takes the colour of its house
    "trim": Material("facade trim", (0.86, 0.84, 0.78)),
    "stone": Material("facade stone", (0.5, 0.48, 0.45)),
    "frame": Material("window frame", (0.9, 0.9, 0.88), roughness=0.4),
    "dark": Material("shop frame", (0.07, 0.08, 0.08), roughness=0.4),
    "wood": Material("door wood", (0.2, 0.11, 0.06), roughness=0.5),
    "blind": Material("blind", (0.78, 0.76, 0.7)),
    "glass": Material("window glass", (0.03, 0.04, 0.05), roughness=0.05),
}


@dataclass
class Piece:
    faces: dict[str, list] = field(default_factory=dict)

    def quad(self, kind: str, *corners: tuple[float, float, float]) -> None:
        """Four corners (right, out, up), counterclockwise as seen from outside."""
        a, b, c, d = ((x, -out, z) for x, out, z in corners)
        self.faces.setdefault(kind, []).extend([a, b, c, a, c, d])

    def flat(self, kind: str, left, right, low, high, out=0.0) -> None:
        if right - left > 1e-6 and high - low > 1e-6:
            self.quad(kind, (left, out, low), (right, out, low), (right, out, high),
                      (left, out, high))  # fmt: skip

    def box(self, kind: str, left, right, low, high, back, out) -> None:
        """Without its back, which nobody sees."""
        self.flat(kind, left, right, low, high, out)
        self.quad(kind, (left, back, low), (left, out, low), (left, out, high), (left, back, high))
        self.quad(kind, (right, out, low), (right, back, low), (right, back, high),
                  (right, out, high))  # fmt: skip
        self.quad(kind, (left, out, high), (right, out, high), (right, back, high),
                  (left, back, high))  # fmt: skip
        self.quad(kind, (left, back, low), (right, back, low), (right, out, low), (left, out, low))

    def hole(self, wall: str, left, right, low, high, top) -> None:
        """A wall as wide as a piece and ``top`` high, with a hole and the sides of the hole."""
        half, deep = BAY_M / 2, -DEEP_M
        self.flat(wall, -half, left, 0, top)
        self.flat(wall, right, half, 0, top)
        self.flat(wall, left, right, 0, low)
        self.flat(wall, left, right, high, top)
        self.quad(wall, (left, 0, low), (left, deep, low), (left, deep, high), (left, 0, high))
        self.quad(wall, (right, deep, low), (right, 0, low), (right, 0, high), (right, deep, high))
        self.quad(wall, (left, 0, low), (right, 0, low), (right, deep, low), (left, deep, low))
        self.quad(wall, (left, deep, high), (right, deep, high), (right, 0, high), (left, 0, high))

    def around(self, kind: str, left, right, low, high, wide, back, out) -> None:
        """Four bars along the inner edge of a rectangle."""
        self.box(kind, left, left + wide, low, high, back, out)
        self.box(kind, right - wide, right, low, high, back, out)
        self.box(kind, left + wide, right - wide, low, low + wide, back, out)
        self.box(kind, left + wide, right - wide, high - wide, high, back, out)

    def window(self, half, low, high, blind=0.0) -> None:
        """Two wings, with a bar across at two thirds."""
        self.flat("glass", -half, half, low, high, -DEEP_M)
        self.around("frame", -half, half, low, high, 0.07, -DEEP_M, -DEEP_M + 0.07)
        self.box("frame", -0.05, 0.05, low, high, -DEEP_M, -DEEP_M + 0.08)
        across = low + (high - low) * 0.68
        self.box("frame", -half, half, across - 0.04, across + 0.04, -DEEP_M, -DEEP_M + 0.075)
        if blind:
            self.flat("blind", -half, half, high - (high - low) * blind, high, -DEEP_M + 0.085)

    def parts(self) -> list[Part]:
        made = []
        for kind, points in self.faces.items():
            points = np.array(points)
            places = np.column_stack([points[:, 0], points[:, 2]]) / 2
            made.append(loose(MATERIALS[kind], points, places))
        return made


def upper(hood: bool, blind: float = 0.0) -> Piece:
    piece, half, low, high = Piece(), 0.58, 0.8, 2.8
    piece.hole("plaster", -half, half, low, high, UPPER_M)
    piece.window(half, low, high, blind)
    piece.box("trim", -half - 0.16, half + 0.16, low - 0.13, low, 0, 0.14)  # sill
    if hood:
        for left, right in ((-half - 0.16, -half), (half, half + 0.16)):
            piece.box("trim", left, right, low, high + 0.16, 0, 0.05)
        piece.box("trim", -half, half, high, high + 0.16, 0, 0.05)
        piece.box("trim", -half - 0.24, half + 0.24, high + 0.26, high + 0.36, 0, 0.2)
        piece.box("trim", -half - 0.16, half + 0.16, high + 0.16, high + 0.26, 0, 0.1)
    return piece


def ground(kind: str) -> Piece:
    piece, half, top = Piece(), BAY_M / 2, GROUND_FLOOR_M
    if kind == "window":
        piece.hole("plaster", -0.6, 0.6, 1.2, 3.1, top)
        piece.window(0.6, 1.2, 3.1)
        piece.box("trim", -0.75, 0.75, 1.08, 1.2, 0, 0.13)
        piece.box("stone", -half, half, 0, 0.7, 0, 0.05)
    elif kind == "door":
        piece.hole("plaster", -0.75, 0.75, 0, 3.1, top)
        deep = -DEEP_M
        piece.flat("wood", -0.75, 0.75, 0, 2.4, deep)
        for left in (-0.68, 0.06):
            for low, high in ((0.15, 1.0), (1.12, 2.28)):
                piece.around("wood", left, left + 0.62, low, high, 0.08, deep, deep + 0.05)
        piece.box("wood", -0.75, 0.75, 2.4, 2.5, deep, deep + 0.09)
        piece.flat("glass", -0.75, 0.75, 2.5, 3.1, deep)
        piece.around("wood", -0.75, 0.75, 2.5, 3.1, 0.06, deep, deep + 0.06)
        piece.box("stone", -0.97, -0.75, 0, 3.32, 0, 0.08)
        piece.box("stone", 0.75, 0.97, 0, 3.32, 0, 0.08)
        piece.box("stone", -0.75, 0.75, 3.1, 3.32, 0, 0.08)
        piece.box("stone", -half, -0.97, 0, 0.7, 0, 0.05)
        piece.box("stone", 0.97, half, 0, 0.7, 0, 0.05)
    else:  # a shop
        piece.hole("plaster", -1.3, 1.3, 0.35, 3.0, top)
        piece.flat("glass", -1.3, 1.3, 0.35, 3.0, -DEEP_M)
        piece.around("dark", -1.3, 1.3, 0.35, 3.0, 0.08, -DEEP_M, -DEEP_M + 0.08)
        piece.box("dark", -0.03, 0.03, 0.35, 3.0, -DEEP_M, -DEEP_M + 0.08)
        piece.box("dark", -1.4, 1.4, 3.05, 3.5, 0, 0.12)  # the board for the name
        piece.box("stone", -half, half, 0, 0.35, 0, 0.05)
    return piece


def ledge(steps: list[tuple[float, float, float]]) -> Piece:
    """One metre long; each step has a bottom, a top and how far it stands out."""
    piece = Piece()
    for low, high, out in steps:
        piece.box("trim", -0.5, 0.5, low, high, 0, out)
    return piece


def kit() -> dict[str, list[Part]]:
    pieces = {
        "upper_plain": upper(False), "upper_plain_blind": upper(False, 0.45),
        "upper_hood": upper(True), "upper_hood_blind": upper(True, 0.3),
        "ground_window": ground("window"), "ground_door": ground("door"),
        "ground_shop": ground("shop"),
        "string_course": ledge([(-0.16, -0.05, 0.08), (-0.05, 0.05, 0.16)]),
        "cornice": ledge([(-0.6, -0.42, 0.08), (-0.42, -0.22, 0.2), (-0.22, 0.0, 0.42)]),
    }  # fmt: skip
    return {name: piece.parts() for name, piece in pieces.items()}


def _inside(points: np.ndarray, rings: list) -> np.ndarray:
    """Which points are in the rings, courtyards left out."""
    found = np.zeros(len(points), bool)
    for ring in rings:
        a = np.array(ring, float)
        b = np.roll(a, -1, axis=0)
        x, y = points[:, 0, None], points[:, 1, None]
        crosses = (a[:, 1] > y) != (b[:, 1] > y)
        rise = np.where(a[:, 1] == b[:, 1], 1.0, b[:, 1] - a[:, 1])
        crosses &= x < a[:, 0] + (y - a[:, 1]) / rise * (b[:, 0] - a[:, 0])
        found ^= crosses.sum(1) % 2 == 1
    return found


def _hidden(starts: np.ndarray, ends: np.ndarray, owners: np.ndarray, houses) -> np.ndarray:
    """How high the house next door covers each wall."""
    along = ends - starts
    length = np.maximum(np.hypot(*along.T), 1e-9)
    out = np.column_stack([along[:, 1], -along[:, 0]]) / length[:, None]
    middles = (starts + ends) / 2 + out * 0.6
    covered = np.zeros(len(starts))
    for number, house in enumerate(houses):
        ring = np.array(house.rings[0], float)
        near = np.flatnonzero(
            ((middles >= ring.min(0)) & (middles <= ring.max(0))).all(1) & (owners != number)
        )
        if len(near):
            near = near[_inside(middles[near], house.rings)]
            covered[near] = np.maximum(covered[near], house.eaves_m)
    return covered


def place_kit(houses: list[Building]) -> tuple[dict[tuple[str, int], list], list[Part]]:
    """For each piece and colour: x, y, z, yaw, stretch along the wall, stretch upwards.

    Also the walls without windows: those against the next house, and the very short ones.
    """
    sides = [
        (a, b, number)
        for number, house in enumerate(houses)
        for ring in house.rings
        for a, b in zip(ring, ring[1:] + ring[:1], strict=True)
        if math.dist(a, b) > 0.02
    ]
    starts, ends = (np.array([side[n] for side in sides], float) for n in (0, 1))
    covered = _hidden(starts, ends, np.array([side[2] for side in sides]), houses)
    pick = random.Random(1)
    looks = [(pick.randrange(len(PLASTER)), pick.random() < 0.6, pick.random() < 0.45)
             for _ in houses]  # fmt: skip
    spots: dict[tuple[str, int], list] = {}
    bare: dict[int, list] = {}

    def put(piece: str, color: int, *spot: float) -> None:
        spots.setdefault((piece, color), []).append(spot)

    for (a, b, number), hidden in zip(sides, covered, strict=True):
        house, (color, hoods, shops) = houses[number], looks[number]
        (x, y), length = a, math.dist(a, b)
        dx, dy = (b[0] - x) / length, (b[1] - y) / length
        yaw, bays = math.atan2(dy, dx), round(length / BAY_M)
        low_house = house.eaves_m < GROUND_FLOOR_M + 0.5 or house.floors < 2
        if hidden >= house.eaves_m - 1.0 or not bays or (low_house and house.eaves_m < 3.0):
            corners = [(*a, 0.0), (*b, 0.0), (*b, house.eaves_m), (*a, house.eaves_m)]
            bare.setdefault(color, []).extend(corners[n] for n in (0, 1, 2, 0, 2, 3))
            continue
        middle = (x + dx * length / 2, y + dy * length / 2)
        put("cornice", color, *middle, house.eaves_m, yaw, length + 0.3, 1.0)
        step = length / bays
        door = pick.randrange(bays) if bays > 1 else -1
        floors = 0 if low_house else house.floors - 1
        ground_m = GROUND_FLOOR_M if floors else house.eaves_m
        if floors:
            put("string_course", color, *middle, ground_m, yaw, length + 0.1, 1.0)
        for bay in range(bays):
            at = (x + dx * step * (bay + 0.5), y + dy * step * (bay + 0.5))
            kind = "ground_door" if bay == door else "ground_shop" if shops else "ground_window"
            if hidden > ground_m - 1.0:
                kind = "ground_window"
            put(kind, color, *at, 0.0, yaw, step / BAY_M, ground_m / GROUND_FLOOR_M)
            for floor in range(floors):
                height = (house.eaves_m - ground_m) / floors
                kind = "upper_hood" if hoods else "upper_plain"
                kind += "_blind" if pick.random() < 0.2 else ""
                put(kind, color, *at, ground_m + floor * height, yaw, step / BAY_M,
                    height / UPPER_M)  # fmt: skip
    walls = [
        loose(Material(f"bare walls {color}", PLASTER[color]), points,
              np.array(points)[:, [0, 2]] / 2)
        for color, points in sorted(bare.items())
    ]  # fmt: skip
    return spots, walls
