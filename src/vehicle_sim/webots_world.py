"""Writes a place as a world for Webots, with one car that carries a camera and a LiDAR.

Webots only looks here: nothing falls or collides. SUMO says where the cars are, and
``webots_sensors.py`` puts them there before each picture.
"""

from pathlib import Path

from PIL import Image, ImageDraw

from vehicle_sim.place import Mesh, Place, roof, walls

STEP_MS = 100  # one picture and one turn of the LiDAR per step: 10 Hz
CAMERA_AT = (0.9, 0.0, 1.45)  # from the centre of the car, on the ground: forwards, left, up
CAMERA_ANGLE = 1.4  # radians, from side to side
LIDAR_AT = (0.0, 0.0, 1.9)
LIDAR_LAYERS, LIDAR_COLUMNS, LIDAR_RANGE_M = 32, 1024, 80.0
FACADES = ((214, 190, 160), (196, 142, 110), (226, 220, 206), (180, 164, 148))
BAY_M, FLOOR_M = 3.4, 3.2  # what one repeat of the facade picture covers


def write(place: Place, others: list[str], width: int, height: int, folder: Path) -> Path:
    """``others`` are the vehicles that Webots shows besides the one with the sensors."""
    folder.mkdir(parents=True, exist_ok=True)
    parts = [_HEADER, _ground(-0.03), _solid("roads", _shape(place.roads, "0.16 0.16 0.17"))]
    parts.append(_solid("dashes", _shape(place.dashes, "0.9 0.9 0.9")))
    for number, color in enumerate(FACADES):
        _draw_facade(color, folder / f"facade{number}.png")
        faces, along, tops = Mesh(), [], Mesh()
        for building in place.buildings[number :: len(FACADES)]:
            mesh, corners = walls(building)
            faces.add(mesh.points, mesh.triangles)
            along += [(u / BAY_M, v / FLOOR_M) for u, v in corners]
            top = roof(building)
            tops.add(top.points, top.triangles)
        look = f'baseColorMap ImageTexture {{ url [ "facade{number}.png" ] }}'
        parts.append(_solid(f"walls{number}", _shape(faces, "1 1 1", look, along)))
        parts.append(_solid(f"roofs{number}", _shape(tops, "0.55 0.38 0.3")))
    for number, name in enumerate(others):
        parts.append(
            f'DEF OTHER{number} Solid {{ translation 0 0 -50 name "{name}" '
            f"children [ {_body('0.75 0.78 0.82')} ] }}\n"
        )
    parts.append(_sensor_car(width, height))
    world = folder / "place.wbt"
    world.write_text("".join(parts))
    return world


_HEADER = f"""#VRML_SIM R2025a utf8
WorldInfo {{ basicTimeStep {STEP_MS} }}
Viewpoint {{ orientation -0.35 0.35 0.87 1.7 position 0 -60 60 }}
Background {{ skyColor [ 0.53 0.72 0.92 ] luminosity 0.9 }}
DirectionalLight {{ direction 0.4 0.5 -0.8 intensity 2.2 ambientIntensity 0.6 }}
"""


def _solid(name: str, children: str) -> str:
    return f'Solid {{ name "{name}" children [ {children} ] }}\n'


def _look(color: str, more: str = "") -> str:
    return (
        f"appearance PBRAppearance {{ baseColor {color} {more} roughness 0.9 metalness 0 "
        "IBLStrength 0.5 }"
    )


def _shape(mesh: Mesh, color: str, more: str = "", along: list | None = None) -> str:
    points = ",".join(f"{x:g} {y:g} {z:g}" for x, y, z in mesh.points)
    corners = mesh.triangles
    faces = ",".join(
        f"{a},{b},{c},-1"
        for a, b, c in zip(corners[::3], corners[1::3], corners[2::3], strict=True)
    )
    texture = ""
    if along:
        texture = (
            "texCoord TextureCoordinate { point [ "
            + ",".join(f"{u:.3f} {v:.3f}" for u, v in along)
            + f" ] }} texCoordIndex [ {faces} ]"
        )
    return (
        f"Shape {{ {_look(color, more)} geometry IndexedFaceSet {{ "
        f"coord Coordinate {{ point [ {points} ] }} coordIndex [ {faces} ] {texture} }} }}\n"
    )


def _ground(z: float) -> str:
    return _solid(
        "ground",
        f"Pose {{ translation 0 0 {z} children [ Shape {{ {_look('0.62 0.6 0.57')} "
        "geometry Plane { size 3000 3000 } } ] }",
    )


def _box(at: str, size: str, color: str) -> str:
    return (
        f"Pose {{ translation {at} children [ Shape {{ {_look(color)} "
        f"geometry Box {{ size {size} }} }} ] }} "
    )


def _body(color: str) -> str:
    wheels = "".join(
        _box(f"{x} {y} 0.32", "0.64 0.22 0.64", "0.05 0.05 0.05")
        for x in (-1.35, 1.35)
        for y in (-0.8, 0.8)
    )
    return (
        _box("0 0 0.65", "4.5 1.8 0.6", color)
        + _box("-0.2 0 1.2", "2.4 1.6 0.5", "0.12 0.14 0.17")
        + wheels
    )


def _sensor_car(width: int, height: int) -> str:
    camera, lidar = (" ".join(map(str, at)) for at in (CAMERA_AT, LIDAR_AT))
    return f"""DEF SENSOR_CAR Robot {{
  name "sensor-car" controller "<extern>" supervisor TRUE
  children [
    {_body("0.1 0.35 0.75")}
    Camera {{ translation {camera} name "camera" fieldOfView {CAMERA_ANGLE}
      width {width} height {height} near 0.1 }}
    Lidar {{ translation {lidar} name "lidar" horizontalResolution {LIDAR_COLUMNS}
      fieldOfView 6.28318 verticalFieldOfView 0.7 numberOfLayers {LIDAR_LAYERS}
      minRange 1 maxRange {LIDAR_RANGE_M} noise 0.0002 type "fixed" }}
  ]
}}
"""


def _draw_facade(color: tuple[int, int, int], target: Path) -> None:
    """One window with its balcony; repeated, it makes the front of a house."""
    image = Image.new("RGB", (128, 128), color)
    draw = ImageDraw.Draw(image)
    darker = tuple(int(c * 0.8) for c in color)
    draw.rectangle((0, 120, 127, 127), fill=darker)
    draw.rectangle((38, 22, 90, 112), fill=(238, 234, 226))
    draw.rectangle((43, 27, 85, 112), fill=(52, 66, 80))
    draw.line((64, 27, 64, 112), fill=(238, 234, 226), width=3)
    draw.rectangle((30, 84, 98, 87), fill=(40, 40, 42))
    for x in range(30, 99, 6):
        draw.line((x, 84, x, 114), fill=(40, 40, 42))
    draw.rectangle((26, 113, 102, 118), fill=darker)
    image.save(target)
