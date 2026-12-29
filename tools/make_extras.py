"""Trees, a car with loose wheels and a smoother ledge for Unreal: ``uv run python tools/make_extras.py``

Writes lod2/string_course.glb, trees/tree0.glb to tree2.glb (10 m high, to be scaled) and car/body.glb and car/wheel0.glb to
wheel3.glb, with the middle of each wheel in wheels.json. Nothing is downloaded: a trunk divides into
branches again and again, and leaves of real geometry grow on the last ones.
"""

import json
import math

import numpy as np
from make_unreal import TARGET

from vehicle_sim import webots_world
from vehicle_sim.model3d import Material, Part, loose, read_glb, write_glb

HEIGHT_M = 10.0
SHAPES = (  # how wide the crown is, where it starts, how far branches lean out, leaves
    {"wide": 3.4, "start": 0.27, "lean": 0.95, "leaves": 5200},  # a round lime tree
    {"wide": 2.4, "start": 0.22, "lean": 0.6, "leaves": 4400},  # a slender one
    {"wide": 4.1, "start": 0.3, "lean": 1.15, "leaves": 5600},  # a wide maple
)


def turned(v: np.ndarray, pick) -> np.ndarray:
    """Any direction at right angles to ``v``."""
    side = np.cross(v, pick.normal(size=3))
    return side / np.linalg.norm(side)


def tube(a, b, ra, rb, sides) -> list[np.ndarray]:
    way = (b - a) / np.linalg.norm(b - a)
    x = np.cross(way, (0.3, 0.9, 0.1))
    x /= np.linalg.norm(x)
    y = np.cross(way, x)
    angle = np.arange(sides + 1) * 2 * math.pi / sides
    ring = np.outer(np.cos(angle), x) + np.outer(np.sin(angle), y)
    low, high = a + ring * ra, b + ring * rb
    return [
        t
        for i in range(sides)
        for t in ((low[i], low[i + 1], high[i + 1]), (low[i], high[i + 1], high[i]))
    ]


def tree(shape: dict, seed: int) -> list[Part]:
    pick = np.random.default_rng(seed)
    wood, tips = [], []
    middle, half = HEIGHT_M * (1 + shape["start"]) / 2, HEIGHT_M * (1 - shape["start"]) / 2

    def inside(p) -> float:
        """Below 1 within the crown."""
        return math.sqrt(
            (p[0] ** 2 + p[1] ** 2) / shape["wide"] ** 2 + ((p[2] - middle) / half) ** 2
        )

    def grow(at, way, length, radius, depth) -> None:
        steps = 3 if depth < 3 else 2
        for n in range(steps):
            to = at + way * length / steps
            if inside(to) > 0.97 and depth:
                to = at + (to - at) * 0.35
            wood.extend(
                tube(
                    at,
                    to,
                    radius * (1 - 0.35 * n / steps),
                    radius * (1 - 0.35 * (n + 1) / steps),
                    max(3, 8 - 2 * depth),
                )
            )
            at = to
            way = way + pick.normal(size=3) * (0.05 if depth == 0 else 0.16)
            way /= np.linalg.norm(way)
            if depth >= 3:
                tips.append(at)
        if depth == 4:
            return
        for n in range((7, 4, 4, 3)[depth]):
            lean = shape["lean"] * pick.uniform(0.6, 1.1) if n or depth else 0.1
            branch = way * math.cos(lean) + turned(way, pick) * math.sin(lean)
            branch[2] += 0.12
            back = at - way * length * pick.uniform(0, 0.4) if n else at
            grow(
                back,
                branch / np.linalg.norm(branch),
                length * pick.uniform(0.6, 0.8) * (0.85 if depth == 0 else 1),
                radius * 0.55,
                depth + 1,
            )

    grow(
        np.array((0.0, 0.0, 0.0)),
        np.array((0.0, 0.0, 1.0)),
        HEIGHT_M * (shape["start"] + 0.12),
        0.2,
        0,
    )
    tips = np.array(tips)
    at = tips[pick.integers(len(tips), size=shape["leaves"])] + pick.normal(
        scale=0.3, size=(shape["leaves"], 3)
    )
    at = at[[inside(p) < 1.05 for p in at]]
    out = at - (0, 0, middle)
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    face = out * 0.7 + pick.normal(scale=0.55, size=at.shape) + (0, 0, 0.35)
    face /= np.linalg.norm(face, axis=1, keepdims=True)
    along = np.cross(face, pick.normal(size=at.shape))
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    across, size = np.cross(face, along), pick.uniform(0.13, 0.24, (len(at), 1))
    # A leaf: four corners like a kite, a little folded along its middle.
    foot, tip = at - along * size, at + along * size
    left, right = (
        at + across * size * 0.62 + face * size * 0.2,
        at - across * size * 0.62 + face * size * 0.2,
    )
    points = np.stack([foot, tip, left, foot, right, tip], axis=1).reshape(-1, 3)
    # The light falls on the crown as on one round body, so the leaves point outwards.
    soft = np.repeat(out * 0.75 + face * 0.25, 6, axis=0)
    soft /= np.linalg.norm(soft, axis=1, keepdims=True)
    shade = np.repeat(
        np.column_stack([pick.random(len(at)), np.clip([inside(p) for p in at], 0, 1)]), 6, axis=0
    )
    bark = np.array(wood).reshape(-1, 3)
    return [loose(Material("bark", (0.16, 0.12, 0.08)), bark, bark[:, [0, 2]]),
            Part(Material("leaves", (0.12, 0.25, 0.05)), points, soft, shade)]  # fmt: skip


def car() -> None:
    """The body, and each wheel around its own middle."""
    folder = TARGET / "car"
    folder.mkdir(exist_ok=True)
    parts = read_glb(webots_world.CAR_MODEL)
    wheel = next(p for p in parts if p.material.name == "wheels")
    rest = [p for p in parts if p.material.name not in ("wheels", "shadow")]
    (folder / "body.glb").write_bytes(write_glb(rest))
    corners, middles = wheel.corners.reshape(-1, 3), []
    at = wheel.points[corners].mean(1)
    for number, (front, left) in enumerate(((1, 1), (1, 0), (0, 1), (0, 0))):
        mine = corners[((at[:, 0] > 0) == front) & ((at[:, 1] > 0) == left)].reshape(-1)
        points = wheel.points[mine]
        middle = (points.min(0) + points.max(0)) / 2
        middles.append([round(float(v) * 100, 2) for v in (middle[0], -middle[1], middle[2])])
        (folder / f"wheel{number}.glb").write_bytes(
            write_glb(
                [Part(wheel.material, points - middle, wheel.normals[mine], wheel.places[mine])]
            )
        )
    (folder / "wheels.json").write_text(json.dumps(middles) + "\n")
    print("wheels at", middles)


def ledge() -> None:
    """The band above the ground floor, 1 m long, with one sloping face: thin steps turn into dots far away."""
    shape = [(0.0, -0.16), (-0.05, -0.16), (-0.11, 0.0), (0.0, 0.07)]  # out of the wall is -y
    points = []
    for (y0, z0), (y1, z1) in zip(shape, shape[1:], strict=False):
        a, b, c, d = (-0.5, y0, z0), (0.5, y0, z0), (0.5, y1, z1), (-0.5, y1, z1)
        points += [a, b, c, a, c, d]
    for x, order in ((-0.5, (0, 2, 1, 0, 3, 2)), (0.5, (0, 1, 2, 0, 2, 3))):
        points += [(x, *shape[n]) for n in order]
    points = np.array(points)
    part = loose(Material("facade trim", (0.86, 0.84, 0.78)), points, points[:, [0, 2]])
    (TARGET / "lod2/string_course.glb").write_bytes(write_glb([part]))


def main() -> None:
    ledge()
    (TARGET / "trees").mkdir(parents=True, exist_ok=True)
    for number, shape in enumerate(SHAPES):
        made = tree(shape, 11 + number)
        (TARGET / f"trees/tree{number}.glb").write_bytes(write_glb(made))
        every = np.vstack([p.points for p in made])
        print(
            f"tree{number}:",
            {p.material.name: len(p.corners) // 3 for p in made},
            "from",
            every.min(0).round(1),
            "to",
            every.max(0).round(1),
        )
    car()


if __name__ == "__main__":
    main()
