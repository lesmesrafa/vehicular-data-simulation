"""The real buildings of Munich for Unreal, from the official 3D model (LoD2) of Bavaria.

    uv run --with "shapely>=2.1" python tools/make_lod2.py ~/webots-bench/munich-data

Writes out/unreal/lod2: city.glb (our streets, with the official roofs and plain walls), facades.json
(where the pieces of tools/facades.py go) and buildings.json. The ground is flat: every building
stands on z = 0, with its own height above the ground.
Data: Bayerische Vermessungsverwaltung – www.geodaten.bayern.de, CC BY 4.0, changed.
"""

import collections
import json
import math
import random
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import shapely
from make_unreal import TARGET, ground, spot
from PIL import Image, ImageDraw
from shapely.geometry import Polygon, box

from vehicle_sim import place
from vehicle_sim.model3d import Material, loose, write_glb

EAST, NORTH = 691540.317, 5336096.375  # the origin in EPSG:25832
TURN = math.radians(1.918841)  # from true north to the north of the grid
HALF_M, CELL_M, STEP_M, BAY_M = 850.0, 0.25, 0.5, place.BAY_M
B = "{http://www.opengis.net/citygml/building/1.0}"
S = "{http://www.opengis.net/citygml/generics/1.0}"
G = "{http://www.opengis.net/gml}"
# Churches, garages, halls, canopies and technical buildings: their walls stay plain.
PLAIN = ("3041", "3042", "3043", "3045", "3046", "3047", "246", "25", "1610")
SHADES = (0.88, 0.97, 1.05)


def local(points: np.ndarray, low: float) -> np.ndarray:
    e, n = points[:, 0] - EAST, points[:, 1] - NORTH
    c, s = math.cos(TURN), math.sin(TURN)
    return np.column_stack([e * c + n * s, n * c - e * s, points[:, 2] - low])


def shapes(node, kind: str, low: float) -> list[list[np.ndarray]]:
    """For each surface its outer ring and its holes, without the repeated last point."""
    made = []
    for surface in node.findall(f"{B}boundedBy/{B}{kind}"):
        for polygon in surface.iter(G + "Polygon"):
            rings = [
                local(np.array(ring.text.split(), float).reshape(-1, 3), low)[:-1]
                for ring in polygon.iter(G + "posList")
            ]
            if len(rings[0]) > 2:
                made.append(rings)
    return made


def read(folder: Path) -> list[dict]:
    houses = {}
    for file in sorted((folder / "lod2").glob("*.gml")):
        for _, node in ET.iterparse(file):
            if node.tag != B + "Building":
                continue
            values = {
                a.get("name"): a.findtext(S + "value") for a in node.iter(S + "stringAttribute")
            }
            low = float(values["HoeheGrund"]) if values.get("HoeheGrund") else None
            grounds = shapes(node, "GroundSurface", low or 0.0)
            if low is not None and grounds:
                middle = np.vstack([rings[0] for rings in grounds]).mean(0)
                if abs(middle[0]) < HALF_M and abs(middle[1]) < HALF_M:
                    street = [a.text for a in node.iter() if a.tag.endswith("ThoroughfareName")]
                    houses[node.get(G + "id")] = {
                        "id": node.get(G + "id"), "low": low, "use": node.findtext(B + "function") or "",
                        "height": float(node.findtext(B + "measuredHeight") or 0), "address": "; ".join(street),
                        "ground": shapely.unary_union([Polygon(r[0][:, :2]).buffer(0) for r in grounds]),
                        "roofs": shapes(node, "RoofSurface", low), "walls": shapes(node, "WallSurface", low),
                    }  # fmt: skip
            node.clear()
    return list(houses.values())


def newell(ring: np.ndarray) -> np.ndarray:
    after = np.roll(ring, -1, 0)
    total = np.cross(ring - ring[0], after - ring[0]).sum(0)
    return total / max(np.linalg.norm(total), 1e-9)


def triangles(shape) -> list[np.ndarray]:
    """The triangles of a flat shape, counterclockwise."""
    made = []
    for part in shapely.get_parts(shape):
        if part.geom_type == "Polygon" and part.area > 0.01:
            for triangle in shapely.get_parts(shapely.constrained_delaunay_triangles(part)):
                corners = np.array(triangle.exterior.coords)[:3]
                (ax, ay), (bx, by), (cx, cy) = corners
                if abs(area := (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)) > 1e-4:
                    made.append(corners if area > 0 else corners[::-1])
    return made


def plane(ring: np.ndarray, normal: np.ndarray) -> tuple[float, float, float]:
    """a, b, c of z = a x + b y + c."""
    a, b = -normal[0] / normal[2], -normal[1] / normal[2]
    middle = ring.mean(0)
    return a, b, middle[2] - a * middle[0] - b * middle[1]


class Heights:
    """How high the roofs are, looked up at any place."""

    def __init__(self):
        self.size = int(2 * (HALF_M + 60) / CELL_M)
        self.board = Image.new("I", (self.size, self.size), 0)
        self.pen, self.planes = ImageDraw.Draw(self.board), [(0.0, 0.0, 0.0)]

    def add(self, ring: np.ndarray, flat: tuple[float, float, float]) -> None:
        half = self.size * CELL_M / 2
        self.pen.polygon(
            [((x + half) / CELL_M, (half - y) / CELL_M) for x, y, _ in ring], fill=len(self.planes)
        )
        self.planes.append(flat)

    def finish(self) -> None:
        self.grid, self.flat = np.array(self.board), np.array(self.planes)

    def at(self, points: np.ndarray) -> np.ndarray:
        half = self.size * CELL_M / 2
        column = np.clip(((points[:, 0] + half) / CELL_M).astype(int), 0, self.size - 1)
        row = np.clip(((half - points[:, 1]) / CELL_M).astype(int), 0, self.size - 1)
        a, b, c = self.flat[self.grid[row, column]].T
        return a * points[:, 0] + b * points[:, 1] + c


def sides(house: dict) -> list[dict]:
    """The walls that lie in one line, joined: where the line starts, its way, and the shape on it."""
    lines = []
    for rings in house["walls"]:
        ring, normal = rings[0], newell(rings[0])
        flat = math.hypot(normal[0], normal[1])
        if flat < 0.9:
            continue
        nx, ny = normal[0] / flat, normal[1] / flat
        way = np.array([-ny, nx])  # to the right, seen from outside
        for line in lines:
            off = (ring[:, :2] - line["at"]) @ line["out"]
            if way @ line["way"] > 0.9994 and np.abs(off).max() < 0.12:
                break
        else:
            line = {"at": ring[0, :2], "way": way, "out": np.array([nx, ny]), "shapes": []}
            lines.append(line)
        flatten = [np.column_stack([(r[:, :2] - line["at"]) @ line["way"], r[:, 2]]) for r in rings]
        line["shapes"].append(Polygon(flatten[0], [r for r in flatten[1:] if len(r) > 2]).buffer(0))
    for line in lines:
        # Close the hair-thin gaps between two surfaces of one wall.
        joined = shapely.unary_union([s.buffer(0.01, join_style="mitre") for s in line["shapes"]])
        line["shape"] = joined.buffer(-0.01, join_style="mitre")
    return lines


def floors_for(height: float) -> list[float]:
    """The heights of the floors that fill a wall, the ground floor first."""
    if height < 6.2:
        return [height]
    options = []
    for upper in range(1, 25):
        first = height - upper * min(max((height - 4.5) / upper, 3.3), 4.2)
        first = min(max(first, 4.0), 5.0)
        each = (height - first) / upper
        options.append((max(0.0, 3.3 - each, each - 4.2), abs(first - 4.5), upper, first, each))
    _, _, upper, first, each = min(options)
    return [first] + [each] * upper


class Town:
    def __init__(self):
        self.spots, self.bare, self.behind = {}, {}, []
        self.pick, self.fronts = random.Random(1), []

    def piece(self, name, color, *spot) -> None:
        self.spots.setdefault((name, color), []).append(spot)

    def front(self, line, left, right, height, color, hoods) -> None:
        """Windows and doors for a rectangle of wall; sections of 5 to 9 bays differ a little."""
        pick, length = self.pick, right - left
        bays = max(1, round(length / BAY_M))
        step, yaw = length / bays, math.atan2(line["way"][1], line["way"][0])

        def at(along):
            return line["at"] + line["way"] * along

        sections, rest = [], bays
        while rest > 9:
            some = pick.randint(5, 9)
            some = min(some, rest - 5)
            sections.append(some)
            rest -= some
        sections.append(rest)
        storeys = floors_for(height)
        middle = at((left + right) / 2)
        if height > 5:
            self.piece("cornice", 0, *middle, height, yaw, length + 0.3, 1.0)
        if len(storeys) > 1:
            self.piece("string_course", 0, *middle, storeys[0], yaw, length + 0.1, 1.0)
        bay, last = 0, None
        for section in sections:
            shade = pick.choice([n for n in range(3) if n != last])
            last, tint = shade, color * 3 + shade
            hood = hoods if pick.random() < 0.7 else not hoods
            shops, door = pick.random() < 0.4, pick.randrange(section) if section > 1 else -1
            for number in range(section):
                x, y = at(left + step * (bay + 0.5))
                bay += 1
                kind = (
                    "ground_door" if number == door else "ground_shop" if shops else "ground_window"
                )
                # A hair larger than the bay, so that no light shines through the joints.
                wide = step / BAY_M * 1.002
                self.piece(
                    kind, tint, x, y, 0.0, yaw, wide, storeys[0] / place.GROUND_FLOOR_M * 1.001
                )
                up = storeys[0]
                for storey in storeys[1:]:
                    kind = "upper_hood" if hood else "upper_plain"
                    kind += "_blind" if pick.random() < 0.2 else ""
                    self.piece(kind, tint, x, y, up, yaw, wide, storey / 3.4 * 1.001)
                    up += storey
        # A dark wall behind the glass, against light from the far side.
        deep = line["out"] * -0.3
        a, b = at(left) + deep, at(right) + deep
        corners = [(*a, 0), (*b, 0), (*b, height), (*a, height)]
        self.behind += [corners[n] for n in (0, 1, 2, 0, 2, 3)]
        self.fronts.append((length, height, len(storeys)))

    def wall(self, house, line, heights, color, hoods) -> None:
        for shape in shapely.get_parts(line["shape"]):
            if shape.geom_type != "Polygon" or shape.area < 0.05:
                continue
            left, low, right, _ = shape.bounds
            cells = max(1, round((right - left) / STEP_M))
            edges = np.linspace(left, right, cells + 1)
            middles = (edges[:-1] + edges[1:]) / 2
            outside = line["at"] + line["way"] * middles[:, None] + line["out"] * 0.7
            cover = heights.at(outside)
            top = []
            for start, end in zip(edges[:-1], edges[1:], strict=True):
                seen = [shape.intersection(shapely.LineString([(s, -50), (s, 200)])).bounds
                        for s in (start + 0.01, end - 0.01)]  # fmt: skip
                top.append(min((b[3] if b == b and len(b) == 4 else 0.0) for b in seen))
            top = np.nan_to_num(np.array(top))
            hidden = [
                box(edges[n] - 0.001, -50, edges[n + 1] + 0.001, cover[n])
                for n in range(cells)
                if cover[n] > 0.5
            ]
            open_ = shape.difference(shapely.unary_union(hidden)) if hidden else shape
            fronts = []
            plain = any(house["use"].split("_")[-1].startswith(code) for code in PLAIN)
            if low < 1.5 and not plain:
                free = (cover < 0.5) & (top > 3.0)
                start = 0
                for n in range(1, cells + 1):
                    if n < cells and free[n] == free[start] and abs(top[n] - top[n - 1]) < 1.4:
                        continue
                    wide = edges[n] - edges[start]
                    if free[start] and wide >= 2.4:
                        height = top[start:n].min()
                        self.front(line, edges[start], edges[n], height, color, hoods)
                        fronts.append(box(edges[start], -50, edges[n], height))
                    start = n
            rest = open_.difference(shapely.unary_union(fronts)) if fronts else open_
            for corners in triangles(rest):
                flat = line["at"] + line["way"] * corners[:, :1]
                self.bare.setdefault(color * 3 + 1, []).extend(
                    np.column_stack([flat, corners[:, 1]])
                )


def photo_is_red(folder: Path, houses: list[dict]) -> list[bool]:
    """Whether a roof is of red tiles, from the aerial photo; the others are slate, metal or copper."""
    tiles = {}
    Image.MAX_IMAGE_PIXELS = None
    red = []
    for house in houses:
        spots = np.array([p for r in house["roofs"] for p in (r[0].mean(0),)])[:, :2]
        spots = np.vstack([spots, [house["ground"].representative_point().coords[0]]])
        c, s = math.cos(TURN), math.sin(TURN)
        votes = []
        for x, y in spots:
            e, n = EAST + x * c - y * s, NORTH + y * c + x * s
            key = (int(e // 1000), int(n // 1000))
            if key not in tiles:
                file = folder / f"dop20/32{key[0]}_{key[1]}.tif"
                tiles[key] = np.asarray(Image.open(file).convert("RGB")) if file.exists() else None
            if tiles[key] is not None:
                row, column = int(((key[1] + 1) * 1000 - n) * 5), int((e - key[0] * 1000) * 5)
                r, _, b = (
                    tiles[key][max(row - 2, 0) : row + 3, max(column - 2, 0) : column + 3]
                    .reshape(-1, 3)
                    .mean(0)
                )
                votes.append(r > 1.25 * b + 8)
        red.append(bool(votes and sum(votes) * 2 >= len(votes)))
    return red


def main() -> None:
    folder = Path(sys.argv[1]).expanduser()
    houses, heights = read(folder), Heights()
    made = {"tiles": [], "dark roofs": [], "flat roofs": []}
    red = photo_is_red(folder, houses)
    for house, tiled in zip(houses, red, strict=True):
        house["top"] = 0.0
        for rings in house["roofs"]:
            normal = newell(rings[0])
            if normal[2] < 0:
                normal = -normal
            if normal[2] < 0.05:
                continue
            flat = plane(rings[0], normal)
            heights.add(rings[0], flat)
            shape = Polygon(rings[0][:, :2], [r[:, :2] for r in rings[1:] if len(r) > 2]).buffer(0)
            kind = "flat roofs" if normal[2] > 0.978 else "tiles" if tiled else "dark roofs"
            for corners in triangles(shape):
                z = flat[0] * corners[:, 0] + flat[1] * corners[:, 1] + flat[2]
                made[kind].extend(np.column_stack([corners, z]))
                house["top"] = max(house["top"], float(z.max()))
    heights.finish()
    town = Town()
    for house in houses:
        color, hoods = town.pick.randrange(len(place.PLASTER)), town.pick.random() < 0.6
        house["fronts"] = len(town.fronts)
        for line in sides(house):
            town.wall(house, line, heights, color, hoods)
        house["fronts"] = town.fronts[house["fronts"] :]

    def tint(number: int) -> list[float]:
        return [round(min(c * SHADES[number % 3], 1.0), 4) for c in place.PLASTER[number // 3]]

    parts = [p for p in ground(place.parts(place.load("munich")))]
    keep = {"paint", "kerbs"}
    parts += [p for p in place.parts(place.load("munich")) if p.material.name in keep]
    for name, points in made.items():
        parts.append(
            place._tiled(
                Material(name, (0.6, 0.3, 0.2) if name == "tiles" else (0.3, 0.3, 0.32)), points
            )
        )
    for number, points in sorted(town.bare.items()):
        parts.append(
            loose(
                Material(f"bare walls {number}", tint(number)),
                points,
                np.array(points)[:, [0, 2]] / 2,
            )
        )
    parts.append(
        loose(
            Material("behind glass", (0.02, 0.02, 0.02)),
            town.behind,
            np.array(town.behind)[:, [0, 2]],
        )
    )
    target = TARGET / "lod2"
    target.mkdir(parents=True, exist_ok=True)
    (target / "city.glb").write_bytes(write_glb(parts))
    fronts = [
        {"piece": name, "color": tint(color), "tint": color,
         "spots": [[*spot(x, y, yaw).values(), round(z * 100, 1), round(wide, 4), round(high, 4)]
                   for x, y, z, yaw, wide, high in spots]}
        for (name, color), spots in sorted(town.spots.items())
    ]  # fmt: skip
    order = ["x", "y", "yaw", "z", "scale_x", "scale_z"]
    (target / "facades.json").write_text(json.dumps({"order": order, "fronts": fronts}) + "\n")
    (target / "buildings.json").write_text(json.dumps([
        {"id": h["id"], "address": h["address"], "official_height": h["height"], "top": round(h["top"], 2),
         "red": r, "ring": [[round(v, 2) for v in p] for p in h["ground"].representative_point().coords],
         "fronts": [[round(float(v), 2) for v in f] for f in h["fronts"]]}
        for h, r in zip(houses, red, strict=True)
    ], ensure_ascii=False) + "\n")  # fmt: skip
    print(
        len(houses),
        "buildings,",
        sum(red),
        "with red tiles;",
        len(town.fronts),
        "fronts of",
        round(sum(f[0] for f in town.fronts) / 1000, 1),
        "km;",
        sum(len(s) for s in town.spots.values()),
        "pieces in",
        len(fronts),
        "groups",
    )
    print({p.material.name: len(p.corners) // 3 for p in parts})
    each = np.array([floors_for(h)[1] for _, h, n in town.fronts if n > 1])
    print(
        f"upper floors: median {np.median(each):.2f} m, from {each.min():.2f} to {each.max():.2f}; "
        f"{np.mean((each > 3.29) & (each < 4.21)):.0%} between 3.3 and 4.2"
    )
    print("floors", sorted(collections.Counter(n for _, _, n in town.fronts).items()))


if __name__ == "__main__":
    main()
