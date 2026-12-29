"""Writes a place as a world for Webots, with one car that carries a camera and a LiDAR.

Webots only looks here: nothing falls or collides. SUMO says where the cars are, and
``webots_sensors.py`` puts them there before each picture.
"""

from pathlib import Path

import numpy as np

from vehicle_sim.model3d import Part, read_glb
from vehicle_sim.place import LAMP_AHEAD_M, LAMP_HEIGHTS, Place, parts

CAR_MODEL = Path(__file__).parent / "models/car.glb"
STEP_MS = 100  # one picture and one turn of the LiDAR per step: 10 Hz
CAMERA_AT = (0.35, 0.0, 1.38)  # behind the windscreen, from the middle of the car on the ground
CAMERA_ANGLE = 1.4  # radians, from side to side
LIDAR_AT = (0.0, 0.0, 1.75)
LIDAR_LAYERS, LIDAR_COLUMNS, LIDAR_RANGE_M = 32, 1024, 80.0
LAMP_COLORS = {"red": (1.0, 0.05, 0.03), "yellow": (1.0, 0.65, 0.0), "green": (0.05, 0.9, 0.35)}
OTHER_COLORS = ((0.75, 0.76, 0.78), (0.08, 0.08, 0.09), (0.5, 0.06, 0.05), (0.9, 0.9, 0.88))


def write(place: Place, others: list[str], width: int, height: int, folder: Path) -> Path:
    """``others`` are the vehicles that Webots shows besides the one with the sensors."""
    folder.mkdir(parents=True, exist_ok=True)
    pictures = _Pictures(folder)
    text = [_HEADER, _solid("ground", _GROUND)]
    text += [_solid(f"place {n}", pictures.shape(part)) for n, part in enumerate(parts(place))]
    text += [_lamps(number, light) for number, light in enumerate(place.traffic_lights)]
    car = read_glb(CAR_MODEL)
    for number, name in enumerate(others):
        color = OTHER_COLORS[number % len(OTHER_COLORS)]
        text.append(
            f'DEF OTHER{number} Solid {{ translation 0 0 -50 name "{name}" '
            f"children [ {pictures.car(car, color)} ] }}\n"
        )
    text.append(_sensor_car(pictures.car(car), width, height))
    world = folder / "place.wbt"
    world.write_text("".join(text))
    return world


_HEADER = f"""#VRML_SIM R2025a utf8
WorldInfo {{ basicTimeStep {STEP_MS} }}
Viewpoint {{ orientation -0.35 0.35 0.87 1.7 position 0 -60 60 }}
Background {{ skyColor [ 0.55 0.72 0.93 ] luminosity 1.0 }}
DirectionalLight {{ direction 0.45 0.6 -0.9 color 1 0.96 0.88 intensity 2.6 ambientIntensity 1 }}
"""
_GROUND = """Pose { translation 0 0 -0.05 children [ Shape {
  appearance PBRAppearance { baseColor 0.55 0.57 0.5 roughness 1 metalness 0 }
  geometry Plane { size 3000 3000 } } ] }"""


class _Pictures:
    """Turns parts into shapes, and keeps their pictures beside the world."""

    def __init__(self, folder: Path):
        self._folder = folder
        self._names: dict[bytes, str] = {}
        self._cars: dict[tuple, str] = {}

    def shape(self, part: Part, color: tuple | None = None) -> str:
        look, picture = part.material, ""
        if look.picture:
            if look.picture not in self._names:
                name = self._names[look.picture] = f"picture{len(self._names)}.jpg"
                (self._folder / name).write_bytes(look.picture)
            picture = f'baseColorMap ImageTexture {{ url [ "{self._names[look.picture]}" ] }}'
        corners = part.corners.reshape(-1, 3)
        color = _text(color or look.color)
        faces = _text(np.column_stack([corners, np.full(len(corners), -1)]))
        return (
            f"Shape {{ appearance PBRAppearance {{ baseColor {color} {picture} "
            f"roughness {look.roughness} metalness {look.metalness} "
            f"transparency {1 - look.alpha:.2f} }} "
            f"geometry IndexedFaceSet {{ coord Coordinate {{ point [ {_text(part.points)} ] }} "
            f"normal Normal {{ vector [ {_text(part.normals)} ] }} "
            f"texCoord TextureCoordinate {{ point [ {_text(part.places)} ] }} "
            f"coordIndex [ {faces} ] normalIndex [ {faces} ] texCoordIndex [ {faces} ] }} }}\n"
        )

    def car(self, parts: list[Part], color: tuple | None = None) -> str:
        """The body of a car. Each shape is written once and then used again."""
        made = []
        for part in parts:
            paint = color if part.material.name == "paint" else None
            key = (part.material.name, paint)
            if key in self._cars:
                made.append(f"USE {self._cars[key]} ")
            else:
                self._cars[key] = f"BODY{len(self._cars)}"
                made.append(f"DEF {self._cars[key]} {self.shape(part, paint)}")
        return "".join(made)


def _text(numbers) -> str:
    numbers = np.asarray(numbers)
    if numbers.dtype.kind == "f":
        numbers = numbers.astype(np.float64).round(3)
    return " ".join(map(str, numbers.ravel().tolist()))


def _solid(name: str, children: str) -> str:
    return f'Solid {{ name "{name}" children [ {children} ] }}\n'


def _lamps(number: int, light) -> str:
    """Three round lamps. Webots lights them by the field ``emissiveColor`` of their look."""
    lamps = "".join(
        f"Pose {{ translation {LAMP_AHEAD_M} 0 {LAMP_HEIGHTS[name]} children [ Shape {{ "
        f"appearance DEF LAMP{number}_{name} PBRAppearance {{ baseColor 0.05 0.05 0.05 "
        "roughness 0.4 metalness 0 emissiveColor 0 0 0 } "
        "geometry Sphere { radius 0.11 subdivision 2 } } ] } "
        for name in LAMP_HEIGHTS
    )
    return (
        f"Solid {{ translation {light.x:.2f} {light.y:.2f} 0 rotation 0 0 1 {light.yaw:.4f} "
        f'name "traffic light {number}" children [ {lamps} ] }}\n'
    )


def _sensor_car(body: str, width: int, height: int) -> str:
    camera, lidar = (" ".join(map(str, at)) for at in (CAMERA_AT, LIDAR_AT))
    return f"""DEF SENSOR_CAR Robot {{
  name "sensor-car" controller "<extern>" supervisor TRUE
  children [
    {body}
    Pose {{ translation {lidar} children [ Shape {{
      appearance PBRAppearance {{ baseColor 0.1 0.1 0.1 roughness 0.4 metalness 0.3 }}
      geometry Cylinder {{ radius 0.07 height 0.1 }} }} ] }}
    Camera {{ translation {camera} name "camera" fieldOfView {CAMERA_ANGLE}
      width {width} height {height} near 0.55 antiAliasing TRUE }}
    Lidar {{ translation {lidar} name "lidar" horizontalResolution {LIDAR_COLUMNS}
      fieldOfView 6.28318 verticalFieldOfView 0.7 numberOfLayers {LIDAR_LAYERS}
      minRange 1 maxRange {LIDAR_RANGE_M} noise 0.0002 type "fixed" }}
  ]
}}
"""
