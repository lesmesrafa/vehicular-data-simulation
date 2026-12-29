"""Three-dimensional models: triangles grouped by material, and glTF files with them."""

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FLOAT, UINT32, ARRAY, ELEMENTS, REPEAT = 5126, 5125, 34962, 34963, 10497


@dataclass(slots=True)
class Material:
    name: str
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    picture: bytes | None = None  # JPEG
    roughness: float = 0.9
    metalness: float = 0.0
    alpha: float = 1.0


@dataclass(slots=True)
class Part:
    """Triangles of one material. A corner has a position, a normal and a place in the picture."""

    material: Material
    points: np.ndarray  # corners x 3
    normals: np.ndarray  # corners x 3
    places: np.ndarray  # corners x 2; the origin of the picture is at its bottom left
    corners: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint32))  # 3 per triangle

    def __post_init__(self):
        self.points = np.asarray(self.points, np.float32).reshape(-1, 3)
        self.normals = np.asarray(self.normals, np.float32).reshape(-1, 3)
        self.places = np.asarray(self.places, np.float32).reshape(-1, 2)
        if not len(self.corners):
            self.corners = np.arange(len(self.points), dtype=np.uint32)
        self.corners = np.asarray(self.corners, np.uint32).reshape(-1)


def loose(material: Material, points, places) -> Part:
    """A part from separate triangles, each one flat."""
    points = np.asarray(points, np.float64).reshape(-1, 3, 3)
    normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return Part(material, points, np.repeat(normals, 3, axis=0), places)


def write_glb(parts: list[Part]) -> bytes:
    """A glTF file. The axes are turned: glTF has y up, here it is z."""
    data, views, accessors = bytearray(), [], []
    images, textures, materials, primitives = [], [], [], []
    used: dict[bytes, int] = {}  # one copy of each picture

    def view(content: bytes, target: int | None = None) -> int:
        data.extend(b"\0" * (-len(data) % 4))
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": len(content)})
        if target:
            views[-1]["target"] = target
        data.extend(content)
        return len(views) - 1

    def accessor(array: np.ndarray, kind: str, component: int, target: int) -> int:
        accessors.append(
            {"bufferView": view(array.tobytes(), target), "componentType": component,
             "count": len(array), "type": kind}
        )  # fmt: skip
        if kind == "VEC3" and target == ARRAY:
            accessors[-1] |= {"min": array.min(0).tolist(), "max": array.max(0).tolist()}
        return len(accessors) - 1

    for part in parts:
        look = part.material
        surface = {"baseColorFactor": [*look.color, look.alpha],
                   "roughnessFactor": look.roughness, "metallicFactor": look.metalness}  # fmt: skip
        if look.picture:
            if look.picture not in used:
                used[look.picture] = len(textures)
                images.append({"bufferView": view(look.picture), "mimeType": "image/jpeg"})
                textures.append({"source": len(images) - 1, "sampler": 0})
            surface["baseColorTexture"] = {"index": used[look.picture]}
        materials.append({"name": look.name, "pbrMetallicRoughness": surface})
        if look.alpha < 1:
            materials[-1]["alphaMode"] = "BLEND"
        turned = [0, 2, 1]
        points, normals = part.points[:, turned], part.normals[:, turned]
        points, normals = points * [1, 1, -1], normals * [1, 1, -1]
        places = part.places * [1, -1] + [0, 1]
        primitives.append({
            "attributes": {
                "POSITION": accessor(points.astype(np.float32), "VEC3", FLOAT, ARRAY),
                "NORMAL": accessor(normals.astype(np.float32), "VEC3", FLOAT, ARRAY),
                "TEXCOORD_0": accessor(places.astype(np.float32), "VEC2", FLOAT, ARRAY),
            },
            "indices": accessor(part.corners, "SCALAR", UINT32, ELEMENTS),
            "material": len(materials) - 1,
        })  # fmt: skip
    tree = {
        "asset": {"version": "2.0", "generator": "vehicle-sim"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": primitives}], "materials": materials,
        "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(data)}],
    }  # fmt: skip
    if images:
        tree |= {"images": images, "textures": textures,
                 "samplers": [{"wrapS": REPEAT, "wrapT": REPEAT,
                               "magFilter": 9729, "minFilter": 9987}]}  # fmt: skip
    text = json.dumps(tree, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    data.extend(b"\0" * (-len(data) % 4))
    size = 12 + 8 + len(text) + 8 + len(data)
    return b"".join([
        struct.pack("<4sII", b"glTF", 2, size),
        struct.pack("<I4s", len(text), b"JSON"), text,
        struct.pack("<I4s", len(data), b"BIN\0"), bytes(data),
    ])  # fmt: skip


def read_glb(file: Path) -> list[Part]:
    """The parts of a file made by :func:`write_glb`; it does not read just any glTF."""
    content = file.read_bytes()
    size = struct.unpack_from("<I", content, 12)[0]
    tree, data = json.loads(content[20 : 20 + size]), content[28 + size :]

    def raw(number: int) -> bytes:
        view = tree["bufferViews"][number]
        return data[view["byteOffset"] : view["byteOffset"] + view["byteLength"]]

    def array(number: int, kind) -> np.ndarray:
        return np.frombuffer(raw(tree["accessors"][number]["bufferView"]), kind)

    parts = []
    for piece in tree["meshes"][0]["primitives"]:
        look = tree["materials"][piece["material"]]
        surface = look["pbrMetallicRoughness"]
        picture = None
        if "baseColorTexture" in surface:
            texture = tree["textures"][surface["baseColorTexture"]["index"]]
            picture = raw(tree["images"][texture["source"]]["bufferView"])
        *color, alpha = surface["baseColorFactor"]
        material = Material(look["name"], tuple(color), picture, surface["roughnessFactor"],
                            surface["metallicFactor"], alpha)  # fmt: skip
        named = piece["attributes"]
        turned = [0, 2, 1]
        points, normals = (
            (array(named[name], np.float32).reshape(-1, 3) * [1, 1, -1])[:, turned]
            for name in ("POSITION", "NORMAL")
        )
        places = (array(named["TEXCOORD_0"], np.float32).reshape(-1, 2) - [0, 1]) * [1, -1]
        parts.append(Part(material, points, normals, places, array(piece["indices"], np.uint32)))
    return parts
