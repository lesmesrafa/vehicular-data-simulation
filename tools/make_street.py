"""Cuts the traced streets into the ground of the city: ``uv run --with "shapely>=2.1" python tools/make_street.py street.json``

Reads out/unreal/lod2/city.glb (from make_lod2.py) and street.json, whose lines were traced from the
aerial photo. Writes ground.glb and houses.glb beside it: the roads with their true width, new kerbs
and the painted lines. Also spots.json and parked.json, without anything standing on the road.
"""

import json
import sys
from pathlib import Path

import numpy as np
import shapely
from make_lod2 import triangles
from make_unreal import TARGET
from shapely.geometry import LineString, Point, Polygon

from vehicle_sim.model3d import Material, loose, read_glb, write_glb
from vehicle_sim.place import KERB_M

GROUND = {"roads": 8.0, "sidewalks": 4.0, "paved": 4.0, "grass": 6.0}


def corners(part) -> np.ndarray:
    return part.points[part.corners].reshape(-1, 3, 3).astype(float)


def level(material, shape, z, size):
    """Triangles of a flat shape, or none."""
    found = triangles(shape)
    return np.array([np.column_stack([t, np.full(3, z)]) for t in found]).reshape(-1, 3)


def main() -> None:
    street, folder = json.loads(Path(sys.argv[1]).read_text()), TARGET / "lod2"
    parts = {p.material.name: p for p in read_glb(folder / "city.glb")}
    beds = shapely.unary_union([Polygon(ring).buffer(0) for ring in street["streets"]])
    road = corners(parts["roads"])
    near = shapely.unary_union(
        [Polygon(t[:, :2]).buffer(0.002) for t in road if beds.distance(Polygon(t[:, :2])) < 5]
    )
    wall = [
        Polygon(t[:, :2])
        for name in ("tiles", "dark roofs", "flat roofs")
        for t in corners(parts[name])
    ]
    wall = shapely.unary_union(
        [w for w in wall if w.is_valid and w.intersects(beds)] or [Polygon()]
    )
    print(
        f"streets {beds.area:.0f} m2, of which already road {beds.intersection(near).area:.0f}, under roofs {beds.intersection(wall).area:.0f}"
    )
    beds = beds.difference(wall.buffer(0.3))
    fresh = shapely.unary_union([p for p in shapely.get_parts(beds.difference(near)) if p.area > 5])
    fresh = fresh.buffer(0.01, join_style="mitre").intersection(
        beds
    )  # a little under the old road: no gap
    cut = shapely.unary_union([fresh, near.intersection(beds.buffer(0.02))]).buffer(
        0.01, join_style="mitre"
    )
    made = []
    for name, size in GROUND.items():
        part, old = parts[name], corners(parts[name])
        flat = shapely.polygons(old[:, :, :2])
        hit = shapely.intersects(flat, cut) & (name != "roads")
        points, z = [old[~hit].reshape(-1, 3)], old[0, 0, 2]
        for shape in flat[hit]:
            points.append(level(part.material, shape.difference(cut), z, size))
        if name == "roads":
            points.append(level(part.material, fresh, z, size))
        points = np.vstack(points)
        made.append(loose(part.material, points, points[:, :2] / size))
    # Kerbs: the old ones inside the new road go, the edge of the new road gets its own.
    old, keep, lines = corners(parts["kerbs"]), [], {}
    inside = fresh.buffer(0.04)
    for t in old:
        flat = t[:, :2]
        a, b = flat[np.argmin(flat @ (1, 0.37))], flat[np.argmax(flat @ (1, 0.37))]
        if LineString([a, b]).intersects(inside):
            lines[tuple(np.round((*a, *b), 3))] = LineString([a, b]).difference(inside)
        else:
            keep.append(t)
    edge = shapely.line_merge(fresh.boundary.difference(near.buffer(0.03)))
    for line in [
        *shapely.get_parts(edge),
        *(p for rest in lines.values() for p in shapely.get_parts(rest)),
    ]:
        along = np.array(line.coords)
        for a, b in zip(along, along[1:], strict=False):
            low, high = [(*p, 0.0) for p in (a, b)], [(*p, KERB_M) for p in (a, b)]
            quad = [low[0], low[1], high[1], low[0], high[1], high[0]]
            keep += [
                np.array(quad[:3]),
                np.array(quad[3:]),
                np.array(quad[2::-1]),
                np.array(quad[:2:-1]),
            ]
    points = np.array(keep).reshape(-1, 3)
    made.append(loose(parts["kerbs"].material, points, points[:, :2]))
    # Paint: ours for the traced streets, the old for all the others.
    old = corners(parts["paint"])
    middle = shapely.points(old[:, :, :2].mean(1))
    old = old[~shapely.intersects(middle, beds.buffer(0.3))]
    white = [
        level(None, Polygon(ring).buffer(0).intersection(beds), 0.015, 1)
        for ring in street["white"]
    ]
    points = np.vstack([old.reshape(-1, 3), *white])
    made.append(loose(parts["paint"].material, points, points[:, :2]))
    points = np.vstack(
        [level(None, Polygon(ring).intersection(beds), 0.01, 1) for ring in street["red"]]
    )
    made.append(loose(Material("cycle red", (0.45, 0.08, 0.07)), points, points[:, :2]))
    (folder / "ground.glb").write_bytes(write_glb(made))
    names = {p.material.name for p in made}
    (folder / "houses.glb").write_bytes(write_glb([p for n, p in parts.items() if n not in names]))
    # Whatever would stand on the new road moves to its edge; what is far from any edge is left out.
    spots, moved = json.loads((TARGET / "spots.json").read_text()), {}
    whole = shapely.unary_union([beds, near])
    for kind, room in (("street_lamps", 0.6), ("traffic_lights", 0.5), ("trees", 1.2)):
        for each in spots[kind]:
            here = Point(each["x"] / 100, -each["y"] / 100)
            if beds.buffer(room).contains(here):
                line = whole.buffer(room).boundary
                to = line.interpolate(line.project(here))
                each["x"], each["y"] = round(to.x * 100, 1), round(-to.y * 100, 1)
                moved.setdefault(kind, []).append(round(to.distance(here), 1))
    (folder / "spots.json").write_text(json.dumps(spots) + "\n")
    parked = [
        {"x": round(p["x"] * 100, 1), "y": round(-p["y"] * 100, 1), "yaw": -p["yaw"]}
        for n, p in enumerate(street["parked"])
        if n not in street.get("too_near", [])
    ]  # mirrors would touch a passing car
    (folder / "parked.json").write_text(json.dumps(parked) + "\n")
    print(
        f"new road {fresh.area:.0f} m2, {len(street['white'])} white pieces, {len(parked)} parked cars;",
        "moved " + ", ".join(f"{len(v)} {k} by up to {max(v)} m" for k, v in moved.items()),
    )
    print({p.material.name: len(p.corners) // 3 for p in made})


if __name__ == "__main__":
    main()
