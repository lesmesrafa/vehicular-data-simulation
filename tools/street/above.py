import sys
from pathlib import Path

W = Path.home() / "webots-bench"
sys.path.insert(0, str(W / "unreal-src/src"))
import json

import numpy as np
from PIL import Image, ImageDraw

from vehicle_sim.model3d import read_glb

col = {
    "roads": (75, 75, 78),
    "sidewalks": (175, 170, 160),
    "paved": (200, 190, 170),
    "grass": (90, 130, 70),
    "paint": (255, 255, 255),
    "cycle red": (200, 50, 40),
}
parts = {p.material.name: p for p in read_glb(W / "unreal-src/out/unreal/lod2/ground.glb")}
F = W / "unreal-src/out/unreal/lod2"
S = Image.new("RGB", (1900, 1500))
for i, (cx, cy, w, h) in enumerate(
    ((345, -190, 95, 75), (385, -30, 95, 75), (290, 0, 95, 75), (110, 95, 95, 75))
):
    k = 10
    im = Image.new("RGB", (w * k, h * k), (255, 0, 255))
    d = ImageDraw.Draw(im)
    px = lambda p: ((p[0] - cx + w / 2) * k, (cy + h / 2 - p[1]) * k)
    for n in col:
        t = parts[n].points[parts[n].corners].reshape(-1, 3, 3)
        m = (
            (t[:, :, 0].max(1) > cx - w / 2)
            & (t[:, :, 0].min(1) < cx + w / 2)
            & (t[:, :, 1].max(1) > cy - h / 2)
            & (t[:, :, 1].min(1) < cy + h / 2)
        )
        for q in t[m]:
            d.polygon([px(p) for p in q], fill=col[n])
    t = parts["kerbs"].points[parts["kerbs"].corners].reshape(-1, 3, 3)
    for q in t:
        d.line([px(p) for p in q], fill=(255, 160, 0))
    for c in json.load(open(F / "parked.json")):
        a = np.radians(-c["yaw"])
        u = np.array((np.cos(a), np.sin(a)))
        v = np.array((-u[1], u[0]))
        o = np.array((c["x"], -c["y"])) / 100
        d.polygon(
            [
                px(o + u * x + v * y)
                for x, y in ((2.3, 0), (1.6, 0.9), (-2.3, 0.9), (-2.3, -0.9), (1.6, -0.9))
            ],
            fill=(60, 90, 200),
        )
    s = json.load(open(F / "spots.json"))
    for kind, c in (
        ("trees", (0, 140, 0)),
        ("street_lamps", (255, 220, 0)),
        ("traffic_lights", (255, 0, 0)),
    ):
        for e in s[kind]:
            x, y = px((e["x"] / 100, -e["y"] / 100))
            d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=c)
    S.paste(im.resize((950, 750)), (950 * (i % 2), 750 * (i // 2)))
S.save("above.png")
