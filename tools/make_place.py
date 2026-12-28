# /// script
# requires-python = ">=3.11"
# dependencies = ["pyarrow>=18", "shapely>=2.1", "eclipse-sumo==1.29.0", "sumo-data==1.29.0",
#                 "sumolib==1.29.0"]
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
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.fs as fs
import shapely
import shapely.ops
import sumo
import sumolib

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
FLOOR_M, USUAL_FLOORS = 3.2, (4, 5, 5, 5, 6)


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


def ground(network: Path) -> tuple[dict, shapely.Geometry]:
    """The asphalt, and the dashes between lanes that go the same way."""
    net = sumolib.net.readNet(str(network), withInternal=True)
    asphalt, dashes = [], Mesh()
    for edge in net.getEdges(withInternal=True):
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
    # Closing small gaps joins the lanes into one surface.
    surface = shapely.union_all(asphalt).buffer(0.3).buffer(-0.3).simplify(0.05)
    roads = Mesh()
    for part in getattr(surface, "geoms", [surface]):
        roads.add(part)
    return {"roads": roads.as_dict(), "dashes": dashes.as_dict()}, surface


def solids(buildings: list[dict], streets: shapely.Geometry) -> list[dict]:
    """Outline and height of the buildings, in metres from the origin."""
    latitude, longitude = ORIGIN
    # Metres per degree on the WGS84 ellipsoid.
    e2, a, phi = 0.00669437999, 6378137.0, math.radians(latitude)
    root = math.sqrt(1 - e2 * math.sin(phi) ** 2)
    north = math.radians(1) * a * (1 - e2) / root**3
    east = math.radians(1) * a / root * math.cos(phi)
    area = shapely.box(WEST, SOUTH, EAST, NORTH)
    made = []
    for building in sorted(buildings, key=lambda b: b["id"]):
        shape = shapely.from_wkb(building["geometry"])
        if building["is_underground"] or not area.intersects(shape):
            continue
        floors = building["num_floors"] or USUAL_FLOORS[
            zlib.crc32(building["id"].encode()) % len(USUAL_FLOORS)
        ]  # fmt: skip
        height = building["height"] or floors * FLOOR_M
        for part in getattr(shape, "geoms", [shape]):
            points = [((x - longitude) * east, (y - latitude) * north) for x, y in
                      part.exterior.coords]  # fmt: skip
            outline = shapely.Polygon(points).simplify(0.3)
            # A mistake in the map or in the width of a street must not leave a wall on it.
            if outline.is_valid and outline.intersects(streets):
                outline = outline.difference(streets.buffer(0.5))
                outline = max(getattr(outline, "geoms", [outline]), key=lambda g: g.area)
            if outline.area < 15 or not outline.is_valid:
                continue
            ring = list(shapely.geometry.polygon.orient(outline).exterior.coords)[:-1]
            position = {point: number for number, point in enumerate(ring)}
            roof = [
                position[point]
                for piece in shapely.constrained_delaunay_triangles(shapely.Polygon(ring)).geoms
                for point in shapely.geometry.polygon.orient(piece).exterior.coords[:3]
            ]
            made.append({
                "height_m": round(height, 1),
                "outline": [[round(x, 2), round(y, 2)] for x, y in ring],
                "roof": roof,
            })  # fmt: skip
    print(len(made), "buildings;", sum(b["height"] is not None for b in buildings), "heights known")
    return made


def main() -> None:
    TARGET.mkdir(parents=True, exist_ok=True)
    roads = [
        road for road in read("transportation", "segment")
        if road["subtype"] == "road" and road["class"] in ROADS and not underground(road)
    ]  # fmt: skip
    signals = [
        thing for thing in read("base", "infrastructure") if thing["class"] == "traffic_signals"
    ]
    with tempfile.TemporaryDirectory() as folder:
        osm = Path(folder) / "place.osm"
        write_osm(roads, signals, osm)
        write_network(osm, TARGET / f"{NAME}.net.xml.gz")
    scene, streets = ground(TARGET / f"{NAME}.net.xml.gz")
    scene = {
        "origin": ORIGIN, "altitude_m": ALTITUDE_M, **scene,
        "buildings": solids(read("buildings", "building"), streets),
    }  # fmt: skip
    text = json.dumps(scene, separators=(",", ":"))
    (TARGET / f"{NAME}.scene.json.gz").write_bytes(gzip.compress(text.encode(), mtime=0))


if __name__ == "__main__":
    main()
