# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pyarrow>=18", "shapely>=2.1", "eclipse-sumo==1.29.0",
#                 "sumo-data==1.29.0", "sumolib==1.29.0"]
# ///
"""Make a place (streets and buildings) from Overture Maps, which holds OpenStreetMap data.

    uv run tools/make_place.py

Only needed to make a new place: the ones in src/vehicle_sim/places are ready to use.
Overture does not say how many lanes a street has, nor the height of most buildings: those
are filled in below by the kind of street and with a usual height.
"""

import gzip
import json
import math
import random
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.fs as fs
import shapely
import shapely.affinity
import shapely.ops
import sumo
import sumolib
from munich_lanes import LANES, WIDTH_M

NAME = "munich"  # Maxvorstadt, between the Alte Pinakothek and the university
RELEASE = "2026-12-16.0"
WEST, SOUTH, EAST, NORTH = 11.5660, 48.1440, 11.5845, 48.1545
ALTITUDE_M = 515.0  # of the ground, about
ORIGIN = ((SOUTH + NORTH) / 2, (WEST + EAST) / 2)
TARGET = Path(__file__).parents[1] / "src/vehicle_sim/places"

ROADS = ("trunk", "primary", "secondary", "tertiary", "residential", "unclassified")
LANES_ONE_WAY = {"trunk": 3, "primary": 3, "secondary": 3, "tertiary": 2}  # others: 1
LANES_BOTH_WAYS = {"trunk": 4, "primary": 4, "secondary": 4}  # both ways together; others: 2
SPEED_KMH = {"trunk": 50, "primary": 50, "secondary": 50, "tertiary": 30}  # others: 30
FLOOR_M, GROUND_FLOOR_M = 3.2, 4.0
SIDEWALK_M = 3.5
# Where the shadow of something one metre high ends: the sun of webots_world.py.
SHADOW = (0.45 / 0.9, 0.6 / 0.9)
ROOF_STEP_M, ROOF_STEPS, ROOF_SLOPE = 1.5, 5, 0.9
GREEN = {"grass", "park", "garden", "meadow", "flowerbed", "playground", "cemetery", "wood",
         "forest", "scrub"}  # fmt: skip


def read(theme: str, kind: str) -> list[dict]:
    s3 = fs.S3FileSystem(anonymous=True, region="us-west-2")
    path = f"overturemaps-us-west-2/release/{RELEASE}/theme={theme}/type={kind}/"
    inside = (
        (pc.field("bbox", "xmin") < EAST) & (pc.field("bbox", "xmax") > WEST)
        & (pc.field("bbox", "ymin") < NORTH) & (pc.field("bbox", "ymax") > SOUTH)
    )  # fmt: skip
    return ds.dataset(path, filesystem=s3).to_table(filter=inside).to_pylist()


def underground(road: dict) -> bool:
    flags = {value for rule in road["road_flags"] or [] for value in rule["values"]}
    levels = [rule["value"] for rule in road["level_rules"] or []]
    return "is_tunnel" in flags or any(level < 0 for level in levels)


def one_way(road: dict) -> int:
    """1: only as drawn, -1: only the other way, 0: both ways."""
    for rule in road["access_restrictions"] or []:
        when = rule["when"] or {}
        limited = when.get("mode") or when.get("using") or when.get("vehicle")
        if rule["access_type"] == "denied" and not limited:
            if when.get("heading") == "backward":
                return 1
            if when.get("heading") == "forward":
                return -1
    return 0


def speed_kmh(road: dict) -> int:
    for rule in road["speed_limits"] or []:
        if rule["max_speed"] and rule["max_speed"]["unit"] == "km/h":
            return min(rule["max_speed"]["value"], 50)
    return SPEED_KMH.get(road["class"], 30)


def write_osm(roads: list[dict], signals: list[dict], target: Path) -> None:
    """Back to the format of OpenStreetMap, which SUMO can read."""
    root = ET.Element("osm", version="0.6")
    nodes: dict[tuple[float, float], int] = {}
    ways = []
    for road in roads:
        points = [(round(x, 7), round(y, 7)) for x, y in shapely.from_wkb(road["geometry"]).coords]
        direction = one_way(road)
        if direction < 0:
            points.reverse()
        lanes = LANES_ONE_WAY.get(road["class"], 1) if direction else (
            LANES_BOTH_WAYS.get(road["class"], 2)
        )  # fmt: skip
        tags = {
            "highway": road["class"], "oneway": "yes" if direction else "no",
            "lanes": str(lanes), "maxspeed": str(speed_kmh(road)),
            "name": (road["names"] or {}).get("primary") or "",
        }  # fmt: skip
        ways.append(([nodes.setdefault(point, len(nodes) + 1) for point in points], tags))
    lit = {shapely.from_wkb(signal["geometry"]).coords[0] for signal in signals}
    lit = {(round(x, 7), round(y, 7)) for x, y in lit}
    for (x, y), number in nodes.items():
        node = ET.SubElement(root, "node", id=str(number), lon=str(x), lat=str(y), version="1")
        if (x, y) in lit:
            ET.SubElement(node, "tag", k="highway", v="traffic_signals")
    print(len(lit & set(nodes)), "of", len(lit), "traffic signals are on a street")
    for number, (refs, tags) in enumerate(ways, 1):
        way = ET.SubElement(root, "way", id=str(number), version="1")
        for ref in refs:
            ET.SubElement(way, "nd", ref=str(ref))
        for key, value in tags.items():
            if value:
                ET.SubElement(way, "tag", k=key, v=value)
    ET.ElementTree(root).write(target, encoding="utf-8")


def move_lanes(network: Path) -> Path:
    """The same network with the measured lanes of munich_lanes.py, which are also more."""
    convert = str(Path(sumo.SUMO_HOME) / "bin/netconvert")
    pieces = network.with_name("pieces")
    subprocess.run([convert, "--sumo-net-file", str(network), "--plain-output-prefix", str(pieces)],
                   check=True)  # fmt: skip
    edges, links = (Path(f"{pieces}.{kind}.xml") for kind in ("edg", "con"))
    tree = ET.parse(links)
    again = {link.get("from") for link in tree.findall("connection") if link.get("to") in LANES}
    for link in tree.findall("*"):  # SUMO makes these again, with their traffic lights
        if link.get("from") in again | LANES.keys() or link.tag != "connection":
            tree.getroot().remove(link)
    tree.write(links)
    moved, set_back = network.with_name("moved.net.xml"), {}
    for _ in range(2):
        tree = ET.parse(edges)
        for edge in tree.findall("edge"):
            lanes = LANES.get(edge.get("id"))
            if not lanes:
                continue
            for lane in edge.findall("lane"):
                edge.remove(lane)
            edge.set("numLanes", str(len(lanes)))
            edge.set("endOffset", f"{set_back.get(edge.get('id'), 0.0):.2f}")
            for number, line in enumerate(lanes):
                shape = " ".join(f"{x},{y}" for x, y in line)
                width = str(WIDTH_M[edge.get("name")])
                ET.SubElement(edge, "lane", index=str(number), width=width, shape=shape)
        tree.write(edges)
        subprocess.run([
            convert, "--node-files", f"{pieces}.nod.xml", "--edge-files", str(edges),
            "--connection-files", str(links), "-o", str(moved),
            "--offset.disable-normalization", "true", "--output.street-names", "true",
            "--no-turnarounds", "true", "--junctions.limit-turn-speed", "2.0",
            "--default.junctions.radius", "6", "--junctions.corner-detail", "5",
        ], check=True)  # fmt: skip
        # SUMO ends a lane at the crossing, but the painted stop line is a little before it.
        made = sumolib.net.readNet(str(moved))
        for name, lanes in LANES.items():
            end = made.getEdge(name).getLane(0).getShape()[-1]
            (ax, ay), (bx, by) = lanes[0][-2:]
            beyond = ((end[0] - bx) * (bx - ax) + (end[1] - by) * (by - ay)) / math.dist(
                (ax, ay), (bx, by)
            )
            set_back[name] = max(0.0, beyond) if beyond < 20 else 0.0
    return moved


def write_network(osm: Path, target: Path) -> None:
    latitude, longitude = ORIGIN
    plain = osm.with_name("place.net.xml")
    subprocess.run([
        str(Path(sumo.SUMO_HOME) / "bin/netconvert"), "--osm-files", str(osm), "-o", str(plain),
        "--proj", f"+proj=tmerc +lat_0={latitude} +lon_0={longitude} +ellps=WGS84 +units=m",
        "--offset.disable-normalization", "true", "--output.street-names", "true",
        "--keep-edges.in-geo-boundary", f"{WEST},{SOUTH},{EAST},{NORTH}",
        "--keep-edges.components", "1", "--remove-edges.isolated", "true",
        "--geometry.remove", "true", "--ramps.guess", "false", "--no-turnarounds", "true",
        "--junctions.join", "true", "--junctions.join-dist", "15", "--junctions.corner-detail", "5",
        "--tls.guess-signals", "true", "--tls.discard-simple", "true", "--tls.join", "true",
        "--junctions.limit-turn-speed", "2.0", "--default.junctions.radius", "6",
    ], check=True)  # fmt: skip
    plain = move_lanes(plain)
    # No time in the file, so that the same map gives the same file.
    text = plain.read_text().split("-->", 1)[-1].lstrip()
    target.write_bytes(gzip.compress(text.encode(), mtime=0))


class Mesh:
    """Triangles that share their corners."""

    def __init__(self):
        self.points: list[list[float]] = []
        self.triangles: list[int] = []

    def add(self, polygon: shapely.Polygon) -> None:
        for piece in shapely.constrained_delaunay_triangles(polygon).geoms:
            ring = shapely.geometry.polygon.orient(piece).exterior.coords[:3]
            self.triangles += range(len(self.points), len(self.points) + 3)
            self.points += [[round(x, 2), round(y, 2)] for x, y in ring]

    def as_dict(self) -> dict:
        return {"points": self.points, "triangles": self.triangles}


def polygons(shape: shapely.Geometry) -> list[shapely.Polygon]:
    parts = getattr(shape, "geoms", [shape])
    return [part for part in parts if part.geom_type == "Polygon" and part.area > 0.05]


def flat(shape: shapely.Geometry) -> dict:
    mesh = Mesh()
    for part in polygons(shape):
        mesh.add(part)
    return mesh.as_dict()


def rings(shape: shapely.Geometry) -> list:
    """The edges of a shape, with the inside always on the left."""
    found = []
    for part in polygons(shape):
        part = shapely.geometry.polygon.orient(part)
        for ring in (part.exterior, *part.interiors):
            found.append([[round(x, 2), round(y, 2)] for x, y in ring.coords[:-1]])
    return found


class Projection:
    """From degrees to metres from the origin, on the WGS84 ellipsoid."""

    def __init__(self):
        e2, a, phi = 0.00669437999, 6378137.0, math.radians(ORIGIN[0])
        root = math.sqrt(1 - e2 * math.sin(phi) ** 2)
        self._scale = np.array([
            math.radians(1) * a / root * math.cos(phi),
            math.radians(1) * a * (1 - e2) / root**3,
        ])  # fmt: skip

    def __call__(self, thing: dict) -> shapely.Geometry:
        origin = np.array([ORIGIN[1], ORIGIN[0]])
        shape = shapely.from_wkb(thing["geometry"])
        return shapely.transform(shape, lambda at: (at - origin) * self._scale)


def streets(network: Path) -> tuple[shapely.Geometry, dict, list]:
    """The asphalt, the dashes between lanes, and the middle line of every street."""
    net = sumolib.net.readNet(str(network), withInternal=True)
    asphalt, dashes, middles = [], Mesh(), []
    for edge in net.getEdges(withInternal=True):
        if edge.getFunction() != "internal":
            middles.append(shapely.LineString(edge.getShape()))
        for lane in edge.getLanes():
            line = shapely.LineString(lane.getShape())
            asphalt.append(line.buffer(lane.getWidth() / 2 + 0.2, cap_style="flat"))
            if edge.getFunction() == "internal" or lane.getIndex() + 1 == edge.getLaneNumber():
                continue
            between = line.offset_curve(lane.getWidth() / 2)
            for start in range(2, int(between.length) - 4, 8):
                dash = shapely.ops.substring(between, start, start + 3)
                dashes.add(dash.buffer(0.07, cap_style="flat"))
    asphalt += [
        shapely.Polygon(node.getShape()).buffer(0) for node in net.getNodes()
        if len(node.getShape()) > 2
    ]  # fmt: skip
    # Closing small gaps joins the lanes into one surface and rounds the corners.
    surface = shapely.union_all(asphalt).buffer(2.0).buffer(-2.0).simplify(0.05)
    return surface, dashes.as_dict(), middles


def crossings(points: list[tuple], surface: shapely.Geometry, middles: list) -> dict:
    """Zebra stripes, or the two broken lines of a crossing with lights."""
    marks, tree, seen = Mesh(), shapely.STRtree(middles), []
    for at, zebra in points:
        number = tree.query_nearest(at)[0]
        line = middles[number]
        if line.distance(at) > 8 or any(at.distance(other) < 7 for other in seen):
            continue
        seen.append(at)
        here = line.project(at)
        a, b = line.interpolate(max(here - 1, 0)), line.interpolate(min(here + 1, line.length))
        length = a.distance(b) or 1.0
        along = np.array([(b.x - a.x) / length, (b.y - a.y) / length])
        across, middle = np.array([-along[1], along[0]]), np.array([at.x, at.y])
        ways = [(0.0, 3.6)] if zebra else [(-1.9, 0.14), (1.9, 0.14)]
        for shift, size in ways:
            for step in range(-20, 21):
                centre = middle + across * step + along * shift
                bar = shapely.LineString([centre - along * size / 2, centre + along * size / 2])
                bar = bar.buffer(0.25, cap_style="flat")
                if surface.contains(bar):
                    marks.add(bar)
    print(len(seen), "crossings")
    return marks.as_dict()


def floors_of(buildings: list[dict], shapes: list[shapely.Geometry]) -> list[int]:
    """Known for some buildings; the others get those of the known ones around them."""
    known = [
        building["num_floors"] or (building["height"] and round(building["height"] / FLOOR_M))
        for building in buildings
    ]
    middles = np.array([(shape.centroid.x, shape.centroid.y) for shape in shapes])
    sure = np.array([number for number, floors in enumerate(known) if floors])
    result = []
    for number, floors in enumerate(known):
        if not floors:
            if shapes[number].area < 60:
                floors = 1  # a shed or a garage
            else:
                away = np.hypot(*(middles[sure] - middles[number]).T)
                floors = int(np.median([known[n] for n in sure[np.argsort(away)[:5]]]))
        result.append(max(1, int(floors)))
    print(len(sure), "of", len(known), "buildings have a known number of floors or height")
    return result


class Surface:
    """Triangles in three dimensions."""

    def __init__(self):
        self.points: list[list[float]] = []

    def add(self, polygon: shapely.Polygon, height) -> None:
        for piece in shapely.constrained_delaunay_triangles(polygon).geoms:
            for x, y in shapely.geometry.polygon.orient(piece).exterior.coords[:3]:
                self.points.append([round(x, 2), round(y, 2), round(height(x, y), 2)])


def roofs(solids: list[tuple[shapely.Geometry, float, bool]]) -> tuple[list, list]:
    """Tiled roofs that rise from every edge, and flat ones."""
    tiles, flats, pitched = Surface(), Surface(), {}
    for shape, eaves, sloping in solids:
        if sloping:
            pitched.setdefault(eaves, []).append(shape)
        else:
            for part in polygons(shape):
                flats.add(part, lambda x, y, z=eaves: z)
    for eaves, shapes in pitched.items():
        # Neighbours of the same height share one roof, as in a real block.
        block = shapely.union_all([shape.buffer(0.2, join_style="mitre") for shape in shapes])
        for outer in polygons(block.buffer(-0.1, join_style="mitre").simplify(0.2)):
            level, z = shapely.MultiPolygon([outer]), eaves
            for _ in range(ROOF_STEPS):
                inner = level.buffer(-ROOF_STEP_M, join_style="mitre").simplify(0.1)
                if inner.is_empty:
                    break
                edge = level.boundary
                rise = ROOF_STEP_M * ROOF_SLOPE
                for part in polygons(level.difference(inner)):
                    tiles.add(part, lambda x, y, z=z, edge=edge, rise=rise: (
                        z + (0 if edge.distance(shapely.Point(x, y)) < 0.3 else rise)
                    ))  # fmt: skip
                level, z = shapely.MultiPolygon(polygons(inner)), z + rise
            for part in polygons(level):
                tiles.add(part, lambda x, y, z=z: z)
    return tiles.points, flats.points


def shadows(solids: list[tuple[shapely.Geometry, float, bool]], trees: list) -> shapely.Geometry:
    """What the houses and the trees keep from the sun, on the ground."""
    dark = []
    for shape, eaves, _ in solids:
        dx, dy = SHADOW[0] * eaves, SHADOW[1] * eaves
        for part in polygons(shape):
            ring = list(part.exterior.coords)
            for (ax, ay), (bx, by) in zip(ring, ring[1:], strict=False):
                side = shapely.Polygon([(ax, ay), (bx, by), (bx + dx, by + dy), (ax + dx, ay + dy)])
                if side.is_valid and side.area > 0.01:
                    dark.append(side)
            dark.append(shapely.affinity.translate(part, dx, dy))
    for x, y, height in trees:
        up = height * 0.65
        dark.append(shapely.Point(x + SHADOW[0] * up, y + SHADOW[1] * up).buffer(height * 0.36, 4))
    return shapely.union_all(dark).simplify(0.1)


def main() -> None:
    TARGET.mkdir(parents=True, exist_ok=True)
    project, pick = Projection(), random.Random(1)
    roads = [
        road for road in read("transportation", "segment")
        if road["subtype"] == "road" and road["class"] in ROADS and not underground(road)
    ]  # fmt: skip
    things = read("base", "infrastructure")
    land = read("base", "land")
    network = TARGET / f"{NAME}.net.xml.gz"
    with tempfile.TemporaryDirectory() as folder:
        osm = Path(folder) / "place.osm"
        write_osm(roads, [thing for thing in things if thing["class"] == "traffic_signals"], osm)
        write_network(osm, network)
    asphalt, dashes, middles = streets(network)

    area = shapely.box(WEST, SOUTH, EAST, NORTH)
    buildings, shapes = [], []
    for building in sorted(read("buildings", "building"), key=lambda b: b["id"]):
        if building["is_underground"] or not area.intersects(
            shapely.from_wkb(building["geometry"])
        ):
            continue
        # A mistake in the map or in the width of a street must not leave a wall on it.
        shape = project(building).buffer(0).difference(asphalt.buffer(0.7)).simplify(0.3)
        shape = shapely.MultiPolygon([part for part in polygons(shape) if part.area > 15])
        if not shape.is_empty and shape.is_valid:
            buildings.append(building)
            shapes.append(shape)
    solids, made = [], []
    for building, shape, floors in zip(
        buildings, shapes, floors_of(buildings, shapes), strict=True
    ):
        eaves = round(GROUND_FLOOR_M + (floors - 1) * FLOOR_M, 1)
        kind = building["roof_shape"]
        sloping = kind != "flat" if kind else floors > 1 and shape.area < 1500
        solids.append((shape, eaves, sloping))
        made.append({"eaves_m": eaves, "floors": floors, "rings": rings(shape)})
    tiles, flats = roofs(solids)
    built = shapely.union_all(shapes)

    green = shapely.union_all([
        project(thing).buffer(0) for thing in read("base", "land_use") + land
        if thing["class"] in GREEN and thing["geometry"]
        and shapely.from_wkb(thing["geometry"]).geom_type.endswith("Polygon")
    ])  # fmt: skip
    everything = shapely.box(*asphalt.bounds).buffer(40, join_style="mitre")
    sidewalk = asphalt.buffer(SIDEWALK_M).difference(asphalt)
    green = green.intersection(everything).difference(asphalt.buffer(SIDEWALK_M)).simplify(0.2)
    paved = everything.difference(shapely.union_all([asphalt, sidewalk, green]))

    def spots(kind: str, source: list[dict], away: float) -> list[shapely.Point]:
        """Where these things stand, unless that is on a street or in a house."""
        blocked = shapely.union_all([asphalt.buffer(away), built.buffer(away)])
        found = [project(thing) for thing in source if thing["class"] == kind]
        return [at for at in found if at.geom_type == "Point"
                and everything.contains(at) and not blocked.contains(at)]  # fmt: skip

    trees = [
        [round(at.x, 1), round(at.y, 1), round(pick.uniform(7.0, 13.0), 1)]
        for at in spots("tree", land, 0.6)
    ]
    lamps = []
    for at in spots("street_lamp", things, 0.2):
        to = shapely.ops.nearest_points(asphalt, at)[0]
        lamps.append([round(at.x, 1), round(at.y, 1),
                      round(math.atan2(to.y - at.y, to.x - at.x), 2)])  # fmt: skip
    crossing = [
        (project(thing), dict(thing["source_tags"] or []).get("crossing") in ("zebra", "marked"))
        for thing in things if thing["class"] == "crossing"
    ]  # fmt: skip
    crossing = [(at, zebra) for at, zebra in crossing if at.geom_type == "Point"]
    print(len(made), "buildings,", len(trees), "trees,", len(lamps), "street lamps")
    dark = shadows(solids, trees)
    grounds = {"roads": asphalt, "sidewalks": sidewalk, "grass": green, "paved": paved}
    scene = {
        "origin": ORIGIN, "altitude_m": ALTITUDE_M,
        "sunny": {name: flat(shape.difference(dark)) for name, shape in grounds.items()},
        "shady": {name: flat(shape.intersection(dark)) for name, shape in grounds.items()},
        "kerbs": rings(asphalt), "dashes": dashes,
        "crossings": crossings(crossing, asphalt, middles),
        "buildings": made, "tiles": tiles, "flats": flats, "trees": trees, "lamps": lamps,
    }  # fmt: skip
    text = json.dumps(scene, separators=(",", ":"))
    (TARGET / f"{NAME}.scene.json.gz").write_bytes(gzip.compress(text.encode(), mtime=0))


if __name__ == "__main__":
    main()
