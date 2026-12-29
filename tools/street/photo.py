"""Cuts the aerial photo along a line in our axes (metres, x east, y north), turned so the line runs to the right."""

import math
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
DATA = Path.home() / "webots-bench/munich-data/dop20"
E0, N0, G = 691540.317, 5336096.375, math.radians(1.918841)
_tiles = {}


def sample(x, y):
    """The colours at these places, between pixels, as floats."""
    e = E0 + x * math.cos(G) - y * math.sin(G)
    n = N0 + y * math.cos(G) + x * math.sin(G)
    out = np.zeros(x.shape + (3,), np.float32)
    te, tn = np.floor(e / 1000).astype(int), np.floor(n / 1000).astype(int)
    for t in set(zip(te.ravel().tolist(), tn.ravel().tolist())):
        if t not in _tiles:
            _tiles[t] = np.asarray(Image.open(DATA / f"32{t[0]}_{t[1]}.tif").convert("RGB"))
        im = _tiles[t]
        k = (te == t[0]) & (tn == t[1])
        c = np.clip((e[k] - t[0] * 1000) * 5 - 0.5, 0, 4998.99)
        r = np.clip(((t[1] + 1) * 1000 - n[k]) * 5 - 0.5, 0, 4998.99)
        c0, r0 = c.astype(int), r.astype(int)
        fc, fr = (c - c0)[:, None], (r - r0)[:, None]
        out[k] = (im[r0, c0] * (1 - fc) + im[r0, c0 + 1] * fc) * (1 - fr) + (
            im[r0 + 1, c0] * (1 - fc) + im[r0 + 1, c0 + 1] * fc
        ) * fr
    return out


class Strip:
    """s runs along the line from a to b, t to its left."""

    def __init__(self, a, b, half, step=0.1):
        self.a = np.array(a, float)
        d = np.array(b, float) - self.a
        self.length = float(np.hypot(*d))
        self.d = d / self.length
        self.n = np.array([-self.d[1], self.d[0]])
        self.half, self.step = half, step
        s, t = np.arange(0, self.length, step), np.arange(half, -half, -step)
        S, T = np.meshgrid(s, t)
        self.image = sample(*self.to_xy(S, T))

    def to_xy(self, s, t):
        return self.a[0] + self.d[0] * s + self.n[0] * t, self.a[1] + self.d[1] * s + self.n[1] * t
