import numpy as np
import small as nd
from photo import Strip
from PIL import Image, ImageDraw

for name, a, b in (("a", (378, -23), (46, 116)), ("b", (46, 116), (-255, 242))):
    s = Strip(a, b, 11)
    I = s.image
    L = I.mean(2)
    m = nd.uniform_filter1d(nd.uniform_filter1d(L, 25, axis=0), 25, axis=1)
    J = np.where(L[..., None] < 95, I * np.clip(130 / (m[..., None] + 6), 1, 4), I)
    im = Image.fromarray(np.clip(J, 0, 255).astype(np.uint8)).resize(
        (I.shape[1] * 2, 440), Image.BICUBIC
    )
    d = ImageDraw.Draw(im)
    for x in range(0, im.size[0], 200):
        d.text((x, 0), str(x // 20), fill=(255, 0, 255))
        d.line([(x, 10), (x, 22)], fill=(255, 0, 255))
    for t in range(-10, 11, 2):
        for x in range(0, im.size[0], 200):
            d.line([(x, 220 - t * 20), (x + 6, 220 - t * 20)], fill=(255, 255, 0))
        for x in range(0, im.size[0], 1000):
            d.text((x + 8, 215 - t * 20), str(t), fill=(255, 255, 0))
    w = 1900
    S = Image.new("RGB", (w, 450 * 4))
    for i in range(4):
        S.paste(im.crop((i * w, 0, i * w + w, 440)), (0, 450 * i))
    S.save(f"schell-{name}.png")
    print(name, s.length)
