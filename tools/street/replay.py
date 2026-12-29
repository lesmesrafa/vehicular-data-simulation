"""The traffic of a live run again, without pictures: how well the cars keep to the traced lanes, and where they stop."""

import json
import math
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Point

from vehicle_sim import sumo

H = Path(__file__).parent
N, SECONDS = int(sys.argv[1]), float(sys.argv[2])
lanes = json.load(open(H / "../handover/lanes.json"))["lanes"]
lines = [LineString(l["center"]) for l in lanes]
tree = shapely.STRtree(lines)
a, b = np.array((296.0, -358)), np.array((441.0, 118))
d = (b - a) / np.hypot(*(b - a))
n = np.array((-d[1], d[0]))
stops = [
    (73.2, 5.2, -6.5, "north"),
    (109, 13, 5, "south"),
    (325.7, 2.8, -8.9, "north"),
    (361.5, 9.9, 2.6, "south"),
]
stops = [
    (LineString([a + d * s + n * t0, a + d * s + n * t1]), f"Ludwigstr. {h} s={s}")
    for s, t0, t1, h in stops
]
sc = sumo.on_place("munich", vehicles=N, seconds=SECONDS)
off, halts, was, visits = [], [], {}, defaultdict(list)
with tempfile.TemporaryDirectory() as w:
    for k, states in enumerate(sumo.drive(sc, Path(w))):
        for name, s in states.items():
            x, y = sc.origin.to_local(s.latitude, s.longitude)
            p = Point(x, y)
            h = math.radians(90 - s.heading_deg)
            go = np.array((math.cos(h), math.sin(h)))
            i = tree.nearest(p)
            l = lines[i]
            q = l.project(p)
            if 1 < q < l.length - 1 and l.distance(p) < 3:
                t = np.subtract(
                    l.interpolate(min(q + 1, l.length)).coords[0], l.interpolate(q).coords[0]
                )
                if go @ t > 0.9:
                    off.append(min(lines[j].distance(p) for j in tree.query(p.buffer(3))))
                    visits[name].append(s.time_s)
            if s.speed_mps < 0.05 and was.get(name, 1) >= 0.05:
                for line, title in stops:
                    e = p.distance(line)
                    c = np.array(line.interpolate(line.project(p)).coords[0]) - (x, y)
                    if (
                        e < 45
                        and go @ c > -3
                        and abs(go @ (d if "north" in title else -d)) > 0.9
                        and (go @ (d if "north" in title else -d)) > 0
                    ):
                        halts.append((round(s.time_s, 1), name, title, round(float(go @ c), 2)))
            was[name] = s.speed_mps
off = np.array(off)
print(
    f"{len(off)} positions on the traced lanes: off the centre median {np.median(off):.2f}, 90% under {np.quantile(off, 0.9):.2f}, 99% under {np.quantile(off, 0.99):.2f}, most {off.max():.2f} m"
)
print("stops near painted lines (time, car, line, front bumper before the line in m):")
[print(" ", x) for x in halts]
for name, t in visits.items():
    r, s0 = [], t[0]
    for u, v in zip(t, t[1:] + [1e9]):
        if v - u > 3:
            r.append((round(s0), round(u)))
            s0 = v
    print(name, r)
