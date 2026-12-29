"""Finds white strokes on Ludwigstraße: along the street and across it. Writes strokes.json (metres along s, to the left t)."""

import json
import sys
from pathlib import Path

import numpy as np
import small as nd
from photo import Strip
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path.home() / "webots-bench/unreal-src/src"))
A, B, HALF = (296, -358), (441, 118), 26


def find(L, white, along, need, longest_gap, shortest):
    """L with the stroke direction as columns. Returns (from, to, row, strength)."""
    side = np.maximum(nd.shift(L, 6), nd.shift(L, -6))
    rel = np.where(white, (L - side) / (side + 12), 0)
    rel = nd.uniform_filter1d(np.clip(rel, -0.3, 0.6), along, axis=1)
    peak = (rel > need) & (rel >= nd.maximum_filter1d(rel, 9, axis=0))
    peak = nd.maximum_filter1d(peak, 3, axis=0)
    peak = nd.close1d(peak, longest_gap)
    out = []
    for r, c, k in nd.pieces(peak):
        if c.stop - c.start < shortest:
            continue
        rows, cols = np.nonzero(k)
        p = np.polyfit(cols, rows, 1) if np.ptp(cols) > 5 else (0, rows.mean())
        w = c.stop - c.start
        out.append(
            (c.start, c.stop, r.start + p[1], r.start + p[1] + p[0] * w, float(rel[r, c][k].mean()))
        )
    return out


if __name__ == "__main__":
    s = Strip(A, B, HALF)
    I = s.image
    L = nd.uniform_filter1d(nd.uniform_filter1d(I.mean(2), 3, axis=0), 3, axis=1)
    sat = (I.max(2) - I.min(2)) / (I.max(2) + 1)
    white = sat < 0.3
    mid = slice(110, 400)  # the carriageway: 15 m left to 14 m right
    W = white.copy()
    W[:110] = False
    W[400:] = False
    a = find(L, W, 11, 0.10, 5, 14)
    b = find(L.T, W.T, 11, 0.10, 5, 18)
    strokes = [
        dict(
            kind="along",
            s=[c0 / 10, c1 / 10],
            t=[round(HALF - r0 / 10, 2), round(HALF - r1 / 10, 2)],
            w=round(v, 2),
        )
        for c0, c1, r0, r1, v in a
    ]
    strokes += [
        dict(
            kind="across",
            s=[round(r0 / 10, 2), round(r1 / 10, 2)],
            t=[HALF - c0 / 10, HALF - c1 / 10],
            w=round(v, 2),
        )
        for c0, c1, r0, r1, v in b
    ]
    json.dump(strokes, open("strokes.json", "w"))
    print(len(a), "along", len(b), "across")
    im = Image.fromarray(np.clip(I * 1.0, 0, 255).astype(np.uint8)).resize(
        (I.shape[1] * 2, I.shape[0] * 2)
    )
    d = ImageDraw.Draw(im)
    px = lambda S, T: (S * 20, (HALF - T) * 20)
    from vehicle_sim import place

    for part in place.parts(place.load("munich")):
        if part.material.name == "kerbs":
            q = part.points[part.corners].reshape(-1, 3, 3)[:, :, :2]
            r = q - s.a
            S, T = r @ s.d, r @ s.n
            for u, v in zip(S, T):
                if (abs(v) < HALF).all() and (u > 0).all() and (u < s.length).all():
                    d.line([px(*z) for z in zip(u, v)], fill=(255, 0, 255), width=2)
    for k in strokes:
        d.line(
            [px(k["s"][0], k["t"][0]), px(k["s"][1], k["t"][1])],
            fill=(0, 255, 0) if k["kind"] == "along" else (0, 200, 255),
            width=2,
        )
    im = im.crop((0, 160, im.size[0], 880))
    n = 5
    w = im.size[0] // n
    for i in range(n):
        c = im.crop((i * w, 0, i * w + w, 720))
        e = ImageDraw.Draw(c)
        for m in range(0, w // 20, 10):
            e.text((m * 20, 2), str(i * w // 20 + m), fill=(255, 255, 0))
        c.save(f"seen{i}.png")
    J = Image.new("RGB", (w, 720 * 2))
    [J.paste(Image.open(f"seen{i}.png"), (0, 720 * j)) for j, i in enumerate((2, 3))]
    J.save("seen23.png")
    J = Image.new("RGB", (w, 720 * 3))
    [J.paste(Image.open(f"seen{i}.png"), (0, 720 * j)) for j, i in enumerate((0, 1, 4))]
    J.save("seen014.png")
