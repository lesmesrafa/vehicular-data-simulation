# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pillow"]
# ///
"""Make src/vehicle_sim/models/car.glb from the Tesla Model 3 of Webots.

    uv run tools/make_car.py

Only needed to make it again. The model is by Cyberbotics, under CC BY 4.0. Here its parts are put
together, its pictures made smaller and its roughness and metalness replaced by one value each.
"""

import io
import math
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vehicle_sim.model3d import Material, Part, loose, write_glb  # noqa: E402

SOURCE = ("https://raw.githubusercontent.com/cyberbotics/webots/R2027a/projects/vehicles/protos/tesla/"
          )  # fmt: skip
BODY_AT = ((1.39, 0, -0.36), (0, -0.707107, -0.707107, -3.141588))
WHEELS_AT = [
    ((2.94, -0.86, 0.03), (1, 0, 0, 1.570796)),
    ((2.94, 0.86, 0.03), (0, -0.707107, -0.707107, -3.141593)),
    ((0, -0.86, 0.02), (1, 0, 0, 1.570796)),
    ((0, 0.86, 0.02), (0, 0.707107, 0.707107, 3.141593)),
]


def fetch(name: str) -> bytes:
    with urllib.request.urlopen(SOURCE + name, timeout=60) as answer:
        return answer.read()


def numbers(text: str, name: str) -> np.ndarray:
    """The list called ``name``."""
    found = re.search(rf"\b{name}\s*\[(.*?)\]", text, re.S)
    return np.array(re.findall(r"[-+.\deE]+", found[1]), float)


def turn(axis_angle: tuple) -> np.ndarray:
    x, y, z, angle = axis_angle
    x, y, z = np.array([x, y, z]) / math.sqrt(x * x + y * y + z * z)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def shape(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points, normals and picture places of every corner of every triangle."""
    text = fetch(f"TeslaModel3{name}.proto").decode()
    points = numbers(text, r"coord Coordinate\s*\{\s*point").reshape(-1, 3)
    places = numbers(text, r"TextureCoordinate\s*\{\s*point").reshape(-1, 2)
    faces, face_places = (
        [list(map(int, face)) for face in split(numbers(text, key).astype(int))]
        for key in ("coordIndex", "texCoordIndex")
    )
    crease = float(re.search(r"creaseAngle\s+([\d.]+)", text)[1])
    corners, spots = [], []
    for face, spot in zip(faces, face_places, strict=True):
        for n in range(1, len(face) - 1):
            corners.append([face[0], face[n], face[n + 1]])
            spots.append([spot[0], spot[n], spot[n + 1]])
    corners, spots = np.array(corners), np.array(spots)
    at = points[corners]
    flat = np.cross(at[:, 1] - at[:, 0], at[:, 2] - at[:, 0])
    size = np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-15)
    unit = flat / size
    around: dict[int, list[int]] = {}
    for number, face in enumerate(corners):
        for corner in face:
            around.setdefault(corner, []).append(number)
    # Round where the angle between faces is small, sharp elsewhere.
    normals = np.empty_like(at)
    for number, face in enumerate(corners):
        for n, corner in enumerate(face):
            near = np.array(around[corner])
            near = near[unit[near] @ unit[number] >= math.cos(crease) - 1e-9]
            total = flat[near].sum(0) if len(near) else unit[number]
            normals[number, n] = total / max(np.linalg.norm(total), 1e-15)
    return at.reshape(-1, 3), normals.reshape(-1, 3), places[spots].reshape(-1, 2)


def split(values: np.ndarray) -> list[np.ndarray]:
    ends = np.flatnonzero(values == -1)
    faces = np.split(values, ends + 1)
    return [face[face >= 0] for face in faces if (face >= 0).any()]


def picture(name: str, size: int, shade: str | None = None) -> bytes:
    image = Image.open(io.BytesIO(fetch(f"textures/tesla_model3_{name}"))).convert("RGB")
    image = image.resize((size, size), Image.LANCZOS)
    if shade:  # the soft shadows are painted into the colour
        dark = Image.open(io.BytesIO(fetch(f"textures/tesla_model3_{shade}"))).convert("L")
        dark = np.asarray(dark.resize((size, size), Image.LANCZOS), float)[..., None] / 255
        image = Image.fromarray((np.asarray(image) * (0.35 + 0.65 * dark)).astype(np.uint8))
    out = io.BytesIO()
    image.save(out, "JPEG", quality=85)
    return out.getvalue()


def placed(material: Material, meshes: list, spots: list) -> Part:
    """The mesh at each spot, with corners that are the same joined again."""
    rows = []
    for (points, normals, places), (at, rotation) in zip(meshes, spots, strict=True):
        way = turn(rotation)
        rows.append(np.hstack([points @ way.T + at, normals @ way.T, places]))
    rows, corners = np.unique(np.vstack(rows).round(4), axis=0, return_inverse=True)
    return Part(material, rows[:, :3], rows[:, 3:6], rows[:, 6:], corners.reshape(-1))


def main() -> None:
    wheel = shape("Wheel")
    parts = [
        placed(Material("paint", (0.05, 0.22, 0.55),
                        picture("bodywork_base_color.png", 1024, "bodywork_occlusion.jpg"),
                        0.3, 0.3), [shape("Coachwork")], [BODY_AT]),
        placed(Material("glass", (0.02, 0.025, 0.03), None, 0.08, 0.2), [shape("Windows")],
               [BODY_AT]),
        placed(Material("lights", (0.75, 0.78, 0.82), None, 0.1, 0.4), [shape("FrontLights")],
               [BODY_AT]),
        placed(Material("details", (1, 1, 1),
                        picture("details_base_color.jpg", 1024, "details_occlusion.jpg"),
                        0.5, 0.2), [shape("Details")], [BODY_AT]),
        placed(Material("wheels", (1, 1, 1),
                        picture("wheels_base_color.png", 512, "wheels_occlusion.jpg"),
                        0.6, 0.3), [wheel] * 4, WHEELS_AT),
    ]  # fmt: skip
    # From the rear axle to the middle of the car, on the ground.
    low = np.min([part.points.min(0) for part in parts], axis=0)
    high = np.max([part.points.max(0) for part in parts], axis=0)
    for part in parts:
        part.points = part.points - np.array([(low[0] + high[0]) / 2, 0, low[2]], np.float32)
    # The dark spot under the car: without it the car seems to float.
    turn = np.linspace(0, 2 * math.pi, 25)
    ring = np.column_stack([np.cos(turn), np.sin(turn)])
    ring = np.sign(ring) * np.abs(ring) ** 0.4 * [2.35, 1.0]  # a rectangle with round corners
    under = [
        (x, y, 0.02) for a, b in zip(ring[:-1], ring[1:], strict=True) for x, y in ((0, 0), a, b)
    ]
    shadow = Material("shadow", (0, 0, 0), alpha=0.55)
    parts.append(loose(shadow, under, np.zeros((len(under), 2))))
    print("size", (high - low).round(2), "triangles", sum(len(p.corners) // 3 for p in parts))
    target = ROOT / "src/vehicle_sim/models/car.glb"
    target.parent.mkdir(exist_ok=True)
    target.write_bytes(write_glb(parts))
    print(target.stat().st_size // 1000, "kB")


if __name__ == "__main__":
    main()
