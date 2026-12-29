"""The same strip with shadows lifted, as five large pictures with a metre grid, plus the strokes found again on it."""

import lines
import numpy as np
import small as nd
from photo import Strip
from PIL import Image, ImageDraw

s = Strip(lines.A, lines.B, 26)
I = s.image
L = I.mean(2)
# local brightness of the ground: a wide mean of what is not nearly white
m = nd.uniform_filter1d(nd.uniform_filter1d(L, 25, axis=0), 25, axis=1)
lo = nd.maximum_filter1d(nd.maximum_filter1d((m < 62).astype(np.uint8), 5, 0), 5, 1).astype(float)
J = np.where(L[..., None] < 95, I * np.clip(130 / (m[..., None] + 6), 1, 4), I)
J = np.clip(J, 0, 255)
np.save("lifted.npy", J.astype(np.uint8))
im = (
    Image.fromarray(J.astype(np.uint8))
    .crop((0, 110, I.shape[1], 400))
    .resize((I.shape[1] * 2, 580), Image.BICUBIC)
)
d = ImageDraw.Draw(im)
for t in range(-12, 15, 2):
    y = (260 - t * 10 - 110) * 2
    for x in range(0, im.size[0], 100):
        d.line([(x, y), (x + 6, y)], fill=(255, 255, 0))
    for x in range(0, im.size[0], 1000):
        d.text((x + 8, y - 5), str(t), fill=(255, 255, 0))
for x in range(0, im.size[0], 200):
    d.text((x, 0), str(x // 20), fill=(255, 0, 255))
    d.line([(x, 10), (x, 22)], fill=(255, 0, 255))
n = 5
w = im.size[0] // n
for a, b in ((0, 1), (2, 3), (4, 4)):
    S = Image.new("RGB", (w, 1160))
    S.paste(im.crop((a * w, 0, a * w + w, 580)), (0, 0))
    S.paste(im.crop((b * w, 0, b * w + w, 580)), (0, 580))
    S.save(f"lift{a}.png")
