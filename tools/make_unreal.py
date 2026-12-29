"""Write the place and the car for Unreal Engine: ``uv run python tools/make_unreal.py``.

Unlike in Webots, no shadow is painted here, because Unreal makes its own. Trees, street lamps and
traffic lights are only places on a list, so that better models can stand there. The house fronts
are a kit of pieces, in kit/, and facades.json says where each one goes and in which colour.
"""

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
from facades import kit, place_kit

from vehicle_sim import place, webots_world
from vehicle_sim.model3d import Part, read_glb, write_glb

TARGET = Path(__file__).parents[1] / "out/unreal"
APART = {"leaves", "trunks", "street lamps", "traffic lights"}


def ground(parts: list[Part]) -> list[Part]:
    """The parts in the sun and in the shade, together again and in their own colour."""
    sunny = {p.material.name.split()[1]: p for p in parts if p.material.name.startswith("sunny ")}
    shady = {p.material.name.split()[1]: p for p in parts if p.material.name.startswith("shady ")}
    made = []
    for kind, a in sunny.items():
        b = shady[kind]
        made.append(
            Part(
                replace(a.material, name=kind),
                np.vstack([a.points, b.points]),
                np.vstack([a.normals, b.normals]),
                np.vstack([a.places, b.places]),
                np.concatenate([a.corners, b.corners + len(a.points)]),
            )
        )
    return made


def spot(x: float, y: float, yaw: float = 0.0) -> dict:
    """In the axes of Unreal: centimetres, y to the south, turning clockwise."""
    return {
        "x": round(x * 100, 1),
        "y": round(-y * 100, 1),
        "yaw": round(-math.degrees(yaw), 2),
    }


def main() -> None:
    munich = place.load("munich")
    parts = place.parts(munich)
    still = [p for p in parts if p.material.name not in APART and p.material.name[:5] != "sunny"]
    still = [
        p for p in still if p.material.name[:5] != "shady" and " floors " not in p.material.name
    ]
    pieces, walls = place_kit(munich.buildings)
    (TARGET / "kit").mkdir(parents=True, exist_ok=True)
    for name, piece in kit().items():
        (TARGET / f"kit/{name}.glb").write_bytes(write_glb(piece))
    fronts = [
        {
            "piece": name,
            "color": place.PLASTER[color],
            "spots": [
                [*spot(x, y, yaw).values(), round(z * 100, 1), round(wide, 4), round(high, 4)]
                for x, y, z, yaw, wide, high in spots
            ],
        }
        for (name, color), spots in sorted(pieces.items())
    ]
    order = ["x", "y", "yaw", "z", "scale_x", "scale_z"]
    (TARGET / "facades.json").write_text(json.dumps({"order": order, "fronts": fronts}) + "\n")
    (TARGET / "munich.glb").write_bytes(write_glb(ground(parts) + still + walls))
    car = [p for p in read_glb(webots_world.CAR_MODEL) if p.material.name != "shadow"]
    (TARGET / "car.glb").write_bytes(write_glb(car))
    spots = {
        "trees": [spot(x, y) | {"height": h * 100} for x, y, h in munich.data["trees"]],
        "street_lamps": [spot(*lamp) for lamp in munich.data["lamps"]],
        "traffic_lights": [spot(t.x, t.y, t.yaw) for t in munich.traffic_lights],
    }
    (TARGET / "spots.json").write_text(json.dumps(spots, indent=1) + "\n")
    for file in sorted(TARGET.rglob("*.*")):
        print(f"{file.relative_to(TARGET)}: {file.stat().st_size / 1e6:.1f} MB")
    print({name: len(items) for name, items in spots.items()})
    print({f"{name} {color}": len(spots) for (name, color), spots in sorted(pieces.items())})


if __name__ == "__main__":
    main()
