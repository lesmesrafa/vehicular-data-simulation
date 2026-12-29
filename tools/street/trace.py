"""The painted lines, kerbs and parked cars of Ludwigstraße, traced by eye on the aerial photo of 24 August 2024
(Bayerische Vermessungsverwaltung - www.geodaten.bayern.de, CC BY 4.0) and then moved onto the paint by measuring.
s: metres along the street to the north from (296, -358); t: metres to the left (west). Writes street.json in our axes."""

import json
import math

import numpy as np

A, B = np.array((296.0, -358.0)), np.array((441.0, 118.0))
D = (B - A) / np.hypot(*(B - A))
N = np.array((-D[1], D[0]))
xy = lambda s, t: A + D * s + N * t
KERBS = dict(
    west=[
        (0, 14.2),
        (80, 14.0),
        (110, 13.3),
        (200, 13.0),
        (280, 12.4),
        (332, 11.8),
        (375, 10.9),
        (400, 10.5),
        (450, 10.4),
        (480, 10.0),
        (497, 9.9),
    ],
    east=[
        (0, -6.5),
        (75, -6.7),
        (100, -6.9),
        (180, -7.2),
        (200, -7.9),
        (230, -8.2),
        (290, -8.6),
        (330, -9.0),
        (352, -9.3),
        (400, -9.9),
        (470, -10.2),
        (497, -10.5),
    ],
)
W = 0.15
WIDE = 0.3
solid = [
    (WIDE, [(0, 5.6), (51, 5.3), (73, 5.2)]),
    (WIDE, [(109, 5.0), (125, 4.6), (145, 3.6), (152, 3.0)]),
    (WIDE, [(100, 2.6), (150, 2.9), (200, 2.4), (278, 1.8), (290, 2.7), (326, 2.8)]),
    (
        WIDE,
        [
            (354, 2.6),
            (361, 2.6),
            (374, 2.4),
            (398, 1.9),
            (416, 1.2),
            (425, 0.9),
            (460, 0.35),
            (497, 0),
        ],
    ),
    (WIDE, [(354, 0.5), (363, 0.4), (400, 0.4), (425, 0.7)]),
    (W, [(63.5, 2.6), (73, 2.5)]),
    (W, [(63.5, -0.1), (73, -0.2)]),
    (W, [(63.5, -2.8), (73, -2.9)]),
    (W, [(315, 0), (326, -0.05)]),
    (W, [(315, -2.95), (326, -3)]),
    (W, [(315, -5.8), (326, -5.9)]),
    (W, [(361.5, 8.05), (371, 8.0)]),
    (W, [(361.5, 5.3), (371, 5.2)]),
]
# row of dashes: line, first start, spacing, length, end
dashes = [
    ([(10, 3.0), (63, 2.6)], 10, 6, 3, 62),
    ([(10, 0.2), (63, -0.1)], 10, 6, 3, 62),
    ([(10, -2.6), (63, -2.8)], 10, 6, 3, 62),
    ([(75, 5.15), (100, 5.05)], 74.7, 3, 1.5, 99),
    ([(75, 2.5), (100, 2.55)], 74.7, 3, 1.5, 99),
    ([(82, 10.9), (98, 10.75)], 82.5, 6, 3, 98.5),
    ([(82, 8.1), (98, 7.95)], 82.5, 6, 3, 98.5),
    ([(82, -0.2), (98, -0.15)], 82.5, 6, 3, 98.5),
    ([(82, -3), (98, -3)], 82.5, 6, 3, 98.5),
    ([(113, 10.2), (134, 9.7), (155, 9.1), (198, 8.4)], 113, 6, 3, 198),
    ([(113, 7.5), (128, 7.0), (140, 6.6), (160, 6.1), (198, 5.5)], 113, 6, 3, 198),
    ([(200, 8.15), (219, 8.0), (275, 7.5)], 203, 6.2, 3, 212),
    ([(200, 8.15), (219, 8.0), (275, 7.5)], 218, 9, 3, 276),
    ([(200, 5.4), (219, 5.2), (275, 4.75)], 209, 9, 3, 276),
    ([(280, 7.9), (284, 8.2), (290, 8.75), (328, 8.5), (349, 8.35)], 280, 9, 3, 330),
    ([(280, 5.0), (284, 5.3), (290, 5.9), (328, 5.7), (349, 5.5)], 280, 9, 3, 330),
    ([(336, 8.45), (350, 8.3)], 336, 6, 3, 351),
    ([(336, 5.6), (350, 5.5)], 336, 6, 3, 351),
    ([(336, 2.7), (350, 2.65)], 335.5, 3, 1.5, 351),
    ([(336, 0), (350, 0.1)], 335.5, 3, 1.5, 351),
    ([(336, -2.95), (350, -2.85)], 336, 6, 3, 351),
    ([(336, -5.95), (350, -5.9)], 336, 6, 3, 351),
    ([(112, -2.6), (130, -2.75), (190, -3.0), (220, -3.4), (268, -3.9)], 116, 9, 3, 155),
    ([(155, -2.85), (190, -3.0)], 166, 9, 3, 199),
    # On the edge of the shadow, so only its first dash can be seen; the rest lies midway between its neighbours.
    ([(111, -0.05), (190, -0.2), (268, -0.95)], 111, 9, 3, 270),
    ([(200, -3.15), (220, -3.4), (268, -3.9)], 202, 9, 3, 270),
    ([(279, 1.6), (286, 0.8), (292, 0.4), (315, 0)], 279.5, 6, 3, 314),
    ([(279, -1.4), (287, -2.35), (300, -2.75), (315, -2.95)], 279.5, 6, 3, 314),
    ([(279, -4.1), (287, -5.2), (300, -5.65), (315, -5.8)], 279.5, 6, 3, 314),
    ([(373, 8.05), (400, 7.75), (425, 7.15)], 373, 6, 3, 425),
    ([(373, 5.2), (400, 4.95), (425, 4.0)], 373, 6, 3, 425),
    ([(430, 3.75), (460, 3.4), (497, 2.9)], 430, 9, 3, 497),
    ([(366, -2.1), (400, -2.2), (460, -2.65), (497, -2.9)], 367, 9, 3, 497),
    ([(366, -5), (420, -5.05), (460, -5.5), (497, -5.8)], 367, 9, 3, 497),
    ([(470, 7.85), (483, 7.8)], 470, 3, 1.5, 483),
    ([(463, -8.45), (483, -8.55)], 463.5, 3, 1.5, 482),
    ([(258, -6.6), (263, -6.7)], 258.5, 3, 1.5, 263),
    ([(419, -8.1), (424, -8.1)], 420.5, 3, 2, 424),
]
bays = [
    ([(178, 11.15), (198, 11.1), (236.9, 10.6)], (0, 1)),
    ([(242.1, 10.6), (276.3, 10.3)], (1, 1)),
    ([(445.6, 8.1), (468, 7.85)], (1, 1)),
    ([(484.3, 7.8), (497, 7.6)], (1, 0)),
    ([(153, -6.0), (196, -5.95), (257.6, -6.45)], (1, 1)),
    ([(263.6, -6.65), (276, -6.8)], (1, 1)),
    ([(399, -7.8), (418.5, -8.05)], (0, 1)),
    ([(424.5, -8.15), (462, -8.35)], (1, 1)),
    ([(488, -8.7), (497, -8.6)], (0, 0)),
]
stops = [(73.2, 5.2, -6.5), (109, 13, 5), (325.7, 2.8, -8.9), (361.5, 9.9, 2.6)]
crossings = [
    ((77.4, 12), (77.2, -6.4)),
    ((79.7, 12), (79.6, -6.4)),
    ((101.1, 12), (100.6, -6.7)),
    ((102.8, 12), (102.4, -6.7)),
    ((332.3, 8), (331, -8.8)),
    ((334.8, 11), (334.5, -8.8)),
    ((351.3, 11), (351, -9)),
    ((353.7, 11), (353.4, -9)),
    ((360.4, 11), (360, 2.6)),
]
red = [
    ((332.6, 11.4), (334.4, 11.4), (334.4, 2.9), (332.4, 2.9)),
    ((351.5, 0.2), (353.4, 0.2), (353.2, -9.1), (351.2, -9.1)),
]
arrows = [
    (1, s, t, k)
    for s, ts in (
        (34, ((4.1, "left"), (1.35, "straight"), (-1.4, "straight"))),
        (64, ((4, "left"), (1.2, "straight"), (-1.5, "straight"))),
        (275.5, ((0, "left"), (-2.7, "straight"), (-5.6, "straight"))),
        (295.5, ((1.35, "left"), (-1.35, "straight"), (-4.3, "straight"))),
        (315.5, ((1.2, "left"), (-1.5, "straight"), (-4.4, "straight"), (-7.35, "straight"))),
    )
    for t, k in ts
]
arrows += [
    (-1, s, t, k)
    for s, ts in (
        (371.5, ((9.5, "right"), (6.6, "straight"), (3.8, "straight"))),
        (391.5, ((9.4, "right"), (6.5, "straight"), (3.6, "straight"))),
        (411.5, ((9.2, "right"), (6.1, "straight"), (3.25, "straight"))),
    )
    for t, k in ts
]
cars = [(s, 11.9, -1) for s in (183, 195.6, 202, 215.5, 229.8, 245.5, 251.5)] + [
    (273, 11.5, -1),
    (450, 9.4, -1),
    (455.7, 9.4, -1),
    (487.5, 9, -1),
    (493.5, 9, -1),
]
cars += (
    [(s, -6.75, 1) for s in (158, 167.5, 172.8, 183, 189, 193.7)]
    + [(s, -7.15, 1) for s in (201, 212, 217.3, 224, 230.6)]
    + [(242.5, -7.4, 1), (248.6, -7.5, 1), (254.6, -7.5, 1), (265.8, -7.6, 1), (272.3, -7.7, 1)]
    + [(s, -8.85, 1) for s in (430, 434.4, 439.7, 445.5, 450.8, 460)]
    + [(495.7, -9.5, 1)]
)
at = lambda line, s: float(np.interp(s, *zip(*line)))


def measured():
    """Moves each row onto the paint: the middle of the brightest thin stroke within half a metre."""
    import small as nd
    from photo import Strip

    st = Strip(A, B, 26)
    L = nd.uniform_filter1d(nd.uniform_filter1d(st.image.mean(2), 3, axis=0), 3, axis=1)
    before, after, seen, total = [], [], 0, 0

    def offs(line, pieces):
        out = []
        for a, b in pieces:
            for s in np.arange(a + 0.75, b - 0.5, 1.5):
                r0 = (26 - at(line, s)) * 10
                c = int(s * 10)
                rows = np.arange(int(r0) - 14, int(r0) + 15)
                if c + 6 > L.shape[1] or c < 6 or rows[0] < 0:
                    continue
                p = L[rows, c - 6 : c + 6].mean(1)
                bg = np.minimum(np.roll(p, 6), np.roll(p, -6))
                rel = (p - np.maximum(np.roll(p, 6), np.roll(p, -6))) / (bg + 12)
                rel[:9] = rel[-9:] = 0
                k = rel.argmax()
                out.append((s, 26 - (rows[k] + 0.5) / 10 - at(line, s) if rel[k] > 0.09 else None))
        return out

    def fit(line, pieces):
        nonlocal seen, total
        o = offs(line, pieces)
        good = [(s, d) for s, d in o if d is not None]
        total += len(o)
        seen += len(good)
        before.extend(abs(d) for _, d in good)
        if len(good) < 4:
            return line, len(good)
        g = np.array(good)
        new = [(s, t + float(np.median(g[np.argsort(abs(g[:, 0] - s))[:7], 1]))) for s, t in line]
        after.extend(abs(d) for _, d in offs(new, pieces) if d is not None)
        return new, len(good)

    runs = lambda s0, gap, n, end: [(s, min(s + n, end)) for s in np.arange(s0, end - n / 2, gap)]
    for i, (w, l) in enumerate(solid):
        solid[i] = (w, fit(l, [(l[0][0], l[-1][0])])[0])
    for i, (l, *r) in enumerate(dashes):
        dashes[i] = (fit(l, runs(*r))[0], *r)
    for i, (l, e) in enumerate(bays):
        bays[i] = (fit(l, [(l[0][0], l[-1][0])])[0], e)
    q = lambda v: "median %.2f m, 90%% under %.2f m" % (np.median(v), np.quantile(v, 0.9))
    print(f"paint found at {seen} of {total} places; off before: {q(before)}; after: {q(after)}")


def schelling(out):
    """Two straight halves, s to the west, t to the left (south)."""
    halves = [
        dict(
            a=(378, -23),
            b=(46, 116),
            beds=[
                [(8, -5.8), (172, -5.8), (172, 5.8), (8, 5.6)],
                [(200, -5.7), (330, -5.7), (330, 5.7), (200, 5.7)],
            ],
            north=[
                (s, -4.6)
                for s in (
                    46.5,
                    51.5,
                    61,
                    65.5,
                    70,
                    75.5,
                    80.5,
                    86,
                    92,
                    97.9,
                    114.5,
                    127,
                    132,
                    137.5,
                    153,
                    159,
                    164,
                    169,
                    201.5,
                    209,
                    223,
                    231.7,
                    240.6,
                    265.6,
                    270.4,
                    275.6,
                    281,
                    288,
                    293.5,
                    304.6,
                    316,
                )
            ],
            south=[
                (s, 4.8)
                for s in (
                    34,
                    57.5,
                    80.5,
                    86.5,
                    92,
                    97,
                    102,
                    107,
                    113.5,
                    118,
                    133,
                    139,
                    144,
                    149,
                    156.5,
                    165,
                    170.2,
                )
            ]
            + [
                (s, 4.5)
                for s in (209, 215.5, 226, 239.5, 264.5, 271.5, 277, 283.5, 289, 294, 299.7, 308)
            ],
            solid=[
                [(41, -3.5), (100, -3.5)],
                [(105.2, -3.5), (117.5, -3.5)],
                [(122.6, -3.5), (172.4, -3.5)],
                [(31.5, 3.9), (64, 3.8)],
                [(78, 3.8), (119.5, 3.8)],
                [(131, 3.8), (158, 3.7)],
                [(4.3, 0.3), (12, 0.25)],
                [(162, 0.05), (172.5, 0.05)],
            ],
            dash=[(13.5, 161, 0.15)],
            ends=[
                (41, -3.5),
                (100, -3.5),
                (105.2, -3.5),
                (117.5, -3.5),
                (122.6, -3.5),
                (31.5, 3.9),
                (64, 3.8),
                (78, 3.8),
                (119.5, 3.8),
            ],
            stop=[(4.3, 0.3, 5), (172.6, 0, -3.5)],
        ),
        dict(
            a=(46, 116),
            b=(-255, 242),
            beds=[
                [(14, -6.2), (196, -6.2), (196, 5.0), (14, 5.3)],
                [(228, -6.8), (303, -6.8), (303, 4.4), (228, 4.9)],
            ],
            north=[
                (s, -5.3)
                for s in (52, 59.5, 70, 97.4, 106.2, 112, 117, 122, 137.7, 142.5, 152.5, 161)
            ]
            + [
                (s, -5.9)
                for s in (224.5, 229, 233.3, 241.5, 266.4, 271.5, 276.8, 283, 298.5, 303.2)
            ],
            south=[
                (s, 4.1)
                for s in (
                    31,
                    54.5,
                    60.5,
                    74.5,
                    79,
                    84.5,
                    89.5,
                    113,
                    117.8,
                    122.5,
                    127,
                    132.5,
                    138,
                    147,
                    152.5,
                )
            ]
            + [(s, 3.3) for s in (253, 258.5, 264.5, 276.5, 281.5, 288, 298.5)],
            solid=[],
            dash=[],
            ends=[],
            stop=[],
        ),
    ]
    for h in halves:
        a, b = np.array(h["a"], float), np.array(h["b"], float)
        d = (b - a) / np.hypot(*(b - a))
        n = np.array((-d[1], d[0]))
        yaw = math.degrees(math.atan2(d[1], d[0]))
        P = lambda pts: [[round(float(v), 3) for v in a + d * s + n * t] for s, t in pts]
        out["streets"] += [P(k) for k in h["beds"]]
        for l in h["solid"]:
            (s0, t0), (s1, t1) = l
            out["white"].append(
                P([(s0, t0 + 0.07), (s1, t1 + 0.07), (s1, t1 - 0.07), (s0, t0 - 0.07)])
            )
        for s0, s1, t in h["dash"]:
            for s in np.arange(s0, s1 - 2, 4.5):
                out["white"].append(
                    P([(s, t + 0.07), (s + 2.8, t + 0.07), (s + 2.8, t - 0.07), (s, t - 0.07)])
                )
        for s, t in h["ends"]:
            out["white"].append(
                P(
                    [
                        (s - 0.07, t),
                        (s + 0.07, t),
                        (s + 0.07, t + math.copysign(2, t)),
                        (s - 0.07, t + math.copysign(2, t)),
                    ]
                )
            )
        for s, t0, t1 in h["stop"]:
            out["white"].append(P([(s - 0.2, t0), (s + 0.2, t0), (s + 0.2, t1), (s - 0.2, t1)]))
        for way, cars in ((0, h["north"]), (180, h["south"])):
            for s, t in cars:
                x, y = P([(s, t)])[0]
                out["parked"].append(
                    dict(
                        x=round(x, 2),
                        y=round(y, 2),
                        yaw=round((yaw + way + 180) % 360 - 180, 2),
                        street="Schellingstraße",
                    )
                )


def main():
    measured()
    strokes = []  # each: four corners

    def ribbon(line, w, a=None, b=None):
        a = line[0][0] if a is None else a
        b = line[-1][0] if b is None else b
        k = [a] + [s for s, _ in line if a < s < b] + [b]
        for u, v in zip(k, k[1:]):
            strokes.append(
                [
                    (u, at(line, u) + w / 2),
                    (v, at(line, v) + w / 2),
                    (v, at(line, v) - w / 2),
                    (u, at(line, u) - w / 2),
                ]
            )

    for w, l in solid:
        ribbon(l, w)
    for l, s0, gap, n, end in dashes:
        for s in np.arange(s0, end - n / 2, gap):
            ribbon(l, W, s, min(s + n, end))
    for l, ends in bays:
        ribbon(l, W)
        side = 1 if l[0][1] > 0 else -1
        for e, on in zip((l[0], l[-1]), ends):
            if on:
                strokes.append(
                    [
                        (e[0] - 0.08, e[1]),
                        (e[0] + 0.08, e[1]),
                        (e[0] + 0.08, e[1] + side * 2),
                        (e[0] - 0.08, e[1] + side * 2),
                    ]
                )
    for s, a, b in stops:
        strokes.append([(s - 0.25, a), (s + 0.25, a), (s + 0.25, b), (s - 0.25, b)])
    for (s0, t0), (s1, t1) in crossings:
        n = abs(t1 - t0)
        for u in np.arange(0, n - 0.5, 0.75):
            f, g = u / n, (u + 0.5) / n
            p, q = (
                (s0 + (s1 - s0) * f, t0 + (t1 - t0) * f),
                (s0 + (s1 - s0) * g, t0 + (t1 - t0) * g),
            )
            strokes.append(
                [(p[0] - 0.12, p[1]), (p[0] + 0.12, p[1]), (q[0] + 0.12, q[1]), (q[0] - 0.12, q[1])]
            )
    for top, low, a, b, lean in (
        (solid[1][1], solid[2][1], 109.5, 143, 2.2),
        (solid[3][1], solid[4][1], 362, 416, 2.2),
    ):
        for s in np.arange(a, b, 3.9):
            T, U = at(top, s), at(low, s + lean)
            if T - U > 0.35:
                strokes.append([(s, T), (s + 0.7, T), (s + 0.7 + lean, U), (s + lean, U)])
    for way, s, t, kind in arrows:
        p = lambda a, b: (s + way * a, t + way * b)
        if kind == "straight":
            strokes += [
                [p(0, -0.08), p(3.2, -0.08), p(3.2, 0.08), p(0, 0.08)],
                [p(3.2, -0.35), p(5, 0), p(5, 0), p(3.2, 0.35)],
            ]
        else:
            z = 1 if kind == "left" else -1
            strokes += [
                [p(0, -0.08), p(3.6, -0.08), p(3.6, 0.08), p(0, 0.08)],
                [p(3.3, 0), p(3.6, 0), p(4.1, z * 0.5), p(3.7, z * 0.5)],
                [p(3.2, z * 0.45), p(4.7, z * 0.45), p(4.0, z * 1.05), p(3.9, z * 1.05)],
            ]
    turn = math.degrees(math.atan2(D[1], D[0]))
    P = lambda pts: [[round(float(v), 3) for v in xy(*p)] for p in pts]
    out = dict(
        source="Traced from DOP20 of 24 August 2024, Bayerische Vermessungsverwaltung - www.geodaten.bayern.de, CC BY 4.0, changed",
        axes="metres, x east, y north, as in munich.scene.json",
        kerbs={k: P(v) for k, v in KERBS.items()},
        white=[P(k) for k in strokes],
        red=[P(k) for k in red],
        parked=[
            dict(
                x=round(float(xy(s, t)[0]), 2),
                y=round(float(xy(s, t)[1]), 2),
                yaw=round(turn + (0 if w > 0 else 180), 2),
                street="Ludwigstraße",
            )
            for s, t, w in cars
        ],
    )
    out["streets"] = [P(KERBS["west"] + KERBS["east"][::-1])]
    del out["kerbs"]
    schelling(out)
    out["too_near"] = [
        0,
        30,
        31,
        32,
        33,
    ]  # parked cars less than 0.2 m beside a car in its lane, see clash.py
    json.dump(out, open("street.json", "w"), ensure_ascii=False, separators=(",", ":"))
    print(len(out["white"]), "white pieces,", len(out["parked"]), "parked cars")
    from PIL import Image, ImageDraw

    im = Image.fromarray(np.load("lifted.npy")).resize((9952, 1040), Image.BICUBIC)
    d = ImageDraw.Draw(im)
    px = lambda p: (p[0] * 20, (26 - p[1]) * 20)
    for k in strokes:
        d.polygon([px(p) for p in k], outline=(0, 255, 0))
    for k in red:
        d.polygon([px(p) for p in k], outline=(255, 0, 0))
    for l in KERBS.values():
        d.line([px(p) for p in l], fill=(255, 0, 255), width=2)
    for s, t, w in cars:
        d.rectangle(
            [px((s - 2.35, t + 0.95)), px((s + 2.35, t - 0.95))], outline=(255, 160, 0), width=2
        )
    for a in range(5):
        im.crop((a * 1990, 220, a * 1990 + 1990, 780)).save(f"check{a}.png")
    for a, b in ((0, 1), (2, 3)):
        S = Image.new("RGB", (1990, 1130))
        S.paste(Image.open(f"check{a}.png"), (0, 0))
        S.paste(Image.open(f"check{b}.png"), (0, 570))
        S.save(f"check{a}{b}.png")


main()
