"""Does anything stand in a lane that SUMO drives on? Cars are 1.9 m wide (mirrors 2.1) and keep to the lane's middle."""

import gzip
import json
import sys
import xml.etree.ElementTree as X
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

R = Path(__file__).parents[1] / "unreal-src"
O = R / "out/unreal/lod2"
net = X.fromstring(gzip.open(R / "src/vehicle_sim/places/munich.net.xml.gz").read())
scene = json.load(gzip.open(R / "src/vehicle_sim/places/munich.scene.json.gz"))
print(
    "scene keys",
    {k: (len(v) if hasattr(v, "__len__") else v) for k, v in scene.items()},
    "| net",
    net.find("location").attrib["netOffset"],
    net.find("location").attrib["convBoundary"],
)
off = np.array(json.loads(sys.argv[1])) if len(sys.argv) > 1 else np.zeros(2)
lanes = {
    l.get("id"): LineString(
        np.array([[float(v) for v in p.split(",")[:2]] for p in l.get("shape").split()]) + off
    )
    for e in net.iter("edge")
    for l in e.iter("lane")
    if "passenger" in (l.get("allow") or "passenger")
    and "passenger" not in (l.get("disallow") or "")
}
ids, lines = list(lanes), list(lanes.values())
tree = shapely.STRtree(lines)
near = lambda g: min(
    ((lines[i].distance(g), ids[i]) for i in tree.query(g.buffer(6))), default=(99, "")
)
spots = json.load(open(O / "spots.json"))
print({k: len(v) for k, v in spots.items()})
for kind, limit in (("traffic_lights", 1.25), ("street_lamps", 1.25), ("trees", 1.25)):
    bad = [
        (round(d, 2), l, round(s["x"] / 100, 1), round(-s["y"] / 100, 1))
        for s in spots.get(kind, [])
        for d, l in [near(Point(s["x"] / 100, -s["y"] / 100))]
        if d < limit
    ]
    print(kind, "in a lane:", len(bad), bad[:12])
gap = []
for n, c in enumerate(json.load(open(O / "parked.json"))):
    a = np.radians(-c["yaw"])
    d, s = np.array((np.cos(a), np.sin(a))), np.array((-np.sin(a), np.cos(a)))
    m = np.array((c["x"], -c["y"])) / 100
    d_, l = near(
        Polygon([m + d * 2.34 * i + s * 0.95 * j for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1))])
    )
    gap.append((round(d_ - 0.95, 2), n, l, *m.round(1).tolist()))
gap.sort()
print(
    "side gap between parked and passing car, m: smallest",
    [g[:3] for g in gap[:10]],
    "median",
    gap[len(gap) // 2][0],
    "| touching:",
    sum(g[0] < 0 for g in gap),
    "| under 0.3:",
    sum(g[0] < 0.3 for g in gap),
)
print([g for g in gap[:8]])
