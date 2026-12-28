"""The pictures on the surfaces of a place, drawn here: no photographs, no downloads."""

import io
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

GLASS, FRAME = (58, 70, 84), (236, 234, 228)
WHITE, SHADE = (250, 249, 245), (150, 148, 143)


def _jpeg(image: Image.Image) -> bytes:
    out = io.BytesIO()
    image.convert("RGB").save(out, "JPEG", quality=88)
    return out.getvalue()


def _noise(size: int, grains: tuple[int, ...], seed: int) -> np.ndarray:
    """Soft noise around 0 that repeats without a seam; ``grains`` are its sizes in pixels."""
    made, source = np.zeros((size, size)), np.random.default_rng(seed)
    for grain in grains:
        cells = source.normal(size=(size // grain, size // grain))
        wrapped = np.pad(cells, 2, mode="wrap").astype(np.float32)
        side = len(wrapped) * grain
        smooth = np.asarray(Image.fromarray(wrapped).resize((side, side), Image.BICUBIC))
        made += smooth[2 * grain : 2 * grain + size, 2 * grain : 2 * grain + size]
    return made / len(grains)


def _tinted(color: tuple[int, int, int], noise: np.ndarray, strength: float) -> Image.Image:
    shades = np.array(color, float) + noise[..., None] * strength
    return Image.fromarray(shades.clip(0, 255).astype(np.uint8))


def asphalt() -> bytes:
    """8 m x 8 m."""
    return _jpeg(_tinted((88, 89, 92), _noise(512, (1, 2, 64, 128), 1), 11))


def paving() -> bytes:
    """4 m x 4 m of concrete slabs."""
    image = _tinted((168, 164, 157), _noise(512, (1, 4, 64), 2), 8)
    draw, joint = ImageDraw.Draw(image), (136, 133, 127)
    for y in range(0, 512, 64):
        draw.line((0, y, 511, y), fill=joint, width=2)
        for x in range(32 if y % 128 else 0, 512, 64):
            draw.line((x, y, x, y + 63), fill=joint, width=2)
    return _jpeg(image)


def grass() -> bytes:
    """6 m x 6 m."""
    return _jpeg(_tinted((92, 122, 58), _noise(512, (1, 2, 4, 32, 128), 3), 26))


def leaves() -> bytes:
    """3 m x 3 m."""
    return _jpeg(_tinted((78, 112, 48), _noise(256, (4, 8, 16), 4), 48))


def flat_roof() -> bytes:
    """6 m x 6 m."""
    return _jpeg(_tinted((142, 140, 136), _noise(256, (1, 32, 64), 6), 8))


def roof_tiles() -> bytes:
    """2.4 m x 2.4 m, eight rows of eight."""
    image = Image.new("RGB", (256, 256), (92, 46, 34))
    draw, pick = ImageDraw.Draw(image), random.Random(5)
    for y in range(0, 256, 32):
        for x in range(0, 256, 32):
            shade = pick.randint(-14, 14)
            draw.rectangle((x + 2, y, x + 29, y + 27), fill=(158 + shade, 84 + shade, 58 + shade))
    return _jpeg(image.filter(ImageFilter.GaussianBlur(0.8)))


def upper_floors() -> bytes:
    """Four windows side by side on two floors: 12.8 m x 6.4 m. White, to be tinted."""
    image = _plaster(1024, 512)
    draw, pick = ImageDraw.Draw(image), random.Random(7)
    for top in (0, 256):
        draw.rectangle((0, top + 246, 1023, top + 255), fill=(214, 212, 206))
        draw.line((0, top + 255, 1023, top + 255), fill=SHADE)
        for x in range(78, 1024, 256):
            draw.rectangle((x - 13, top + 42, x + 113, top + 214), fill=WHITE)
            draw.rectangle((x - 20, top + 30, x + 120, top + 42), fill=(226, 224, 218))
            draw.line((x - 20, top + 43, x + 120, top + 43), fill=SHADE, width=2)
            _window(draw, pick, (x, top + 50, x + 100, top + 206), panes=2)
            draw.rectangle((x - 18, top + 206, x + 118, top + 216), fill=(228, 226, 220))
            draw.line((x - 18, top + 218, x + 118, top + 218), fill=(140, 138, 133), width=3)
    return _jpeg(image)


def ground_floor() -> bytes:
    """A shop, a door and two windows: 12.8 m x 4 m. White, to be tinted."""
    image = _plaster(1024, 320)
    draw, pick = ImageDraw.Draw(image), random.Random(8)
    for y in range(40, 320, 40):  # joints between big stones
        draw.line((0, y, 1023, y), fill=(196, 194, 188), width=2)
    draw.rectangle((0, 0, 1023, 14), fill=(226, 224, 218))
    draw.line((0, 16, 1023, 16), fill=SHADE, width=3)
    draw.rectangle((0, 296, 1023, 319), fill=SHADE)
    # The shop
    draw.rectangle((24, 40, 232, 66), fill=(92, 74, 58))
    draw.rectangle((24, 66, 232, 296), fill=(62, 62, 64))
    for x in (34, 132):
        _window(draw, pick, (x, 78, x + 90, 288), panes=1)
    # The door
    draw.rectangle((330, 56, 438, 319), fill=WHITE)
    draw.rectangle((342, 68, 426, 319), fill=(84, 62, 46))
    draw.rectangle((350, 78, 418, 116), fill=GLASS)
    for x in (352, 388):
        for y in (130, 218):
            draw.rectangle((x, y, x + 28, y + 74), outline=(58, 42, 30), width=3)
    # The windows
    for x in (590, 846):
        draw.rectangle((x - 13, 72, x + 113, 250), fill=WHITE)
        _window(draw, pick, (x, 82, x + 100, 240), panes=2)
    return _jpeg(image)


def _plaster(width: int, height: int) -> Image.Image:
    noise = np.tile(_noise(256, (1, 4, 128), 9), (height // 256 + 1, width // 256))
    return _tinted((236, 234, 229), noise[:height, :width], 5)


def _window(draw, pick: random.Random, box: tuple[int, int, int, int], panes: int) -> None:
    x0, y0, x1, y1 = box
    draw.rectangle(box, fill=FRAME)
    width = (x1 - x0) / panes
    for pane in range(panes):
        left, right = x0 + pane * width + 5, x0 + (pane + 1) * width - 5
        for y in range(y0 + 6, y1 - 5):  # the sky in the glass: lighter at the top
            light = max(0.0, 0.55 - (y - y0) / (y1 - y0))
            color = tuple(int(c + (150 - c) * light) for c in GLASS)
            draw.line((left, y, right, y), fill=color)
        if pick.random() < 0.6:  # a curtain
            draw.rectangle((left, y0 + 6, left + width * 0.22, y1 - 6), fill=(176, 174, 168))
    if panes > 1:
        bar = y0 + (y1 - y0) * 0.3
        draw.rectangle((x0, bar, x1, bar + 6), fill=FRAME)
