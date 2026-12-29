"""The lanes of both streets between their traced lines, for SUMO. Writes ../handover/lanes.json."""

import json
import math

import numpy as np

at = lambda line, s: float(np.interp(s, *zip(*line)))


def between(a, b, s0, s1, frame, **more):
    k = sorted(
        {
            s0,
            s1,
            *(s for l in (a, b) for s, _ in l if s0 < s < s1),
            *np.arange(math.ceil(s0 / 25) * 25, s1, 25).tolist(),
        }
    )
    pts = [[round(float(v), 2) for v in frame(s, (at(a, s) + at(b, s)) / 2)] for s in k]
    w = [abs(at(a, s) - at(b, s)) for s in k]
    if more["heading"] in ("south", "east"):
        pts, w = pts[::-1], w[::-1]
    return dict(more, center=pts, width_m=round(float(np.mean(w)), 2), width_min_m=round(min(w), 2))


def frame(a, b):
    a, b = np.array(a, float), np.array(b, float)
    d = (b - a) / np.hypot(*(b - a))
    n = np.array((-d[1], d[0]))
    return lambda s, t: a + d * s + n * t


F = frame((296, -358), (441, 118))
L = []


def group(street, heading, part, s0, s1, lines, turns, fr=F):
    """Lines from the kerb side to the middle of the street; lane 0 is the one at the kerb, as in SUMO."""
    for n, (a, b) in enumerate(zip(lines, lines[1:])):
        L.append(
            between(
                a, b, s0, s1, fr, street=street, heading=heading, part=part, lane=n, turns=turns[n]
            )
        )


mid = [(100, 2.6), (150, 2.9), (200, 2.4), (278, 1.8)]
group(
    "Ludwigstraße",
    "north",
    "south of the first junction",
    10,
    73,
    [
        [(10, -6.5), (73, -6.7)],
        [(10, -2.6), (73, -2.9)],
        [(10, 0.2), (73, -0.2)],
        [(10, 3.0), (73, 2.5)],
        [(10, 5.55), (73, 5.2)],
    ],
    ["straight or right", "straight", "straight", "left"],
)
group(
    "Ludwigstraße",
    "north",
    "middle",
    112,
    276,
    [
        [(112, -6.9), (153, -6), (196, -5.95), (257, -6.45), (276, -6.8)],
        [(112, -2.6), (130, -2.75), (190, -3), (220, -3.4), (276, -4.0)],
        [(112, -0.05), (190, -0.2), (276, -1.0)],
        mid,
    ],
    ["straight"] * 3,
)
group(
    "Ludwigstraße",
    "north",
    "before Schellingstraße",
    286,
    326,
    [
        [(286, -8.6), (326, -8.95)],
        [(286, -5.2), (300, -5.65), (326, -5.9)],
        [(286, -2.3), (300, -2.75), (326, -3)],
        [(286, 0.8), (292, 0.4), (326, -0.05)],
        [(286, 2.4), (290, 2.7), (326, 2.8)],
    ],
    ["straight or right", "straight", "straight", "left"],
)
group(
    "Ludwigstraße",
    "north",
    "north of Schellingstraße",
    366,
    497,
    [
        [(366, -7.6), (418, -8.05), (462, -8.35), (497, -8.6)],
        [(366, -5), (420, -5.05), (460, -5.5), (497, -5.8)],
        [(366, -2.1), (400, -2.2), (460, -2.65), (497, -2.9)],
        [(366, 0.4), (400, 0.4), (460, 0.35), (497, 0)],
    ],
    ["straight", "straight", "straight"],
)
group(
    "Ludwigstraße",
    "south",
    "north end",
    430,
    497,
    [
        [(430, 8.1), (468, 7.85), (497, 7.6)],
        [(430, 3.75), (460, 3.4), (497, 2.9)],
        [(430, 0.9), (460, 0.35), (497, 0)],
    ],
    ["straight", "straight"],
)
group(
    "Ludwigstraße",
    "south",
    "before Schellingstraße",
    361.5,
    425,
    [
        [(361, 11.2), (400, 10.5), (425, 10.45)],
        [(361, 8.05), (400, 7.75), (425, 7.15)],
        [(361, 5.3), (400, 4.95), (425, 4.0)],
        [(361, 2.6), (374, 2.4), (398, 1.9), (425, 0.9)],
    ],
    ["right", "straight", "straight"],
)
group(
    "Ludwigstraße",
    "south",
    "middle, by the first dashes",
    200,
    330,
    [
        [(200, 11.1), (236.9, 10.6), (276, 10.3), (284, 11.3), (330, 11.8)],
        [(200, 8.15), (275, 7.5), (284, 8.2), (290, 8.75), (330, 8.5)],
        [(200, 5.4), (275, 4.75), (284, 5.3), (290, 5.9), (330, 5.7)],
        [(200, 2.4), (278, 1.8), (290, 2.7), (330, 2.8)],
    ],
    ["straight"] * 3,
)
group(
    "Ludwigstraße",
    "south",
    "before the first junction",
    109,
    198,
    [
        [(109, 13.2), (178, 11.2), (198, 11.1)],
        [(109, 10.3), (134, 9.7), (155, 9.1), (198, 8.4)],
        [(109, 7.6), (140, 6.6), (160, 6.1), (198, 5.5)],
        [(109, 5), (125, 4.6), (145, 3.6), (152, 3), (198, 2.45)],
    ],
    ["straight or right", "straight", "straight"],
)
S1, S2 = frame((378, -23), (46, 116)), frame((46, 116), (-255, 242))
group(
    "Schellingstraße",
    "west",
    "first block",
    8,
    172,
    [[(8, -3.5), (172, -3.5)], [(8, 0.25), (172, 0.05)]],
    ["any"],
    S1,
)
group(
    "Schellingstraße",
    "east",
    "first block",
    8,
    172,
    [[(8, 3.9), (172, 3.7)], [(8, 0.25), (172, 0.05)]],
    ["any"],
    S1,
)
for f, p, a, b, l, r in (
    (S1, "second block, no line in the middle", 200, 330, -3.5, 3.4),
    (S2, "next blocks, no line in the middle", 14, 196, -4.2, 3.0),
    (S2, "last block, no line in the middle", 228, 303, -4.8, 2.2),
):
    m = (l + r) / 2
    group("Schellingstraße", "west", p, a, b, [[(a, l), (b, l)], [(a, m), (b, m)]], ["any"], f)
    group("Schellingstraße", "east", p, a, b, [[(a, r), (b, r)], [(a, m), (b, m)]], ["any"], f)
json.dump(
    dict(
        axes="metres, x east, y north, as in munich.scene.json; center runs in the driving direction; lane 0 is at the kerb",
        source="Traced from DOP20 of 24 August 2024, Bayerische Vermessungsverwaltung - www.geodaten.bayern.de, CC BY 4.0, changed",
        doubts=[
            "Ludwigstraße south of the first junction was a building site in the photo",
            "where parking bays have no line, the lane at the kerb is measured to the kerb or to the parked cars",
            "northbound, middle: the line between lanes 1 and 2 lies on the edge of a shadow; only its first dash is visible",
        ],
        lanes=L,
    ),
    open("../handover/lanes.json", "w"),
    ensure_ascii=False,
    indent=1,
)
for l in L:
    print(
        l["street"][:6],
        l["heading"],
        l["part"][:28],
        l["lane"],
        l["width_m"],
        l["width_min_m"],
        l["center"][0],
        l["center"][-1],
    )
