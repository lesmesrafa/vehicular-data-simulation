"""Imports Munich and the car, lights them and saves /Game/Maps/Munich. Runs inside the Unreal editor."""

import json
import os

import unreal

SOURCE = os.path.expanduser("~/webots-bench/unreal-src/out/unreal/")
levels = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
library = unreal.EditorAssetLibrary


def bring(name):
    task = unreal.AssetImportTask()
    for key, value in dict(
        filename=SOURCE + name + ".glb",
        destination_path="/Game/" + name,
        automated=True,
        replace_existing=True,
        save=True,
    ).items():
        task.set_editor_property(key, value)
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    meshes = [
        a
        for a in map(library.load_asset, library.list_assets("/Game/" + name))
        if isinstance(a, unreal.StaticMesh)
    ]
    for mesh in meshes:
        box = mesh.get_bounding_box()
        unreal.log(f"MUNICH {name}: {mesh.get_path_name()} from {box.min} to {box.max}")
    return meshes


def put(kind, x=0, y=0, z=0, yaw=0, pitch=0, label=None):
    actor = actors.spawn_actor_from_class(
        kind, unreal.Vector(x, y, z), unreal.Rotator(roll=0, pitch=pitch, yaw=yaw)
    )
    if label:
        actor.set_actor_label(label)
    return actor


def stand(mesh, x, y, z, yaw, label, scale=(1, 1, 1)):
    actor = put(unreal.StaticMeshActor, x, y, z, yaw, label=label)
    actor.static_mesh_component.set_static_mesh(mesh)
    actor.set_actor_scale3d(unreal.Vector(*scale))
    return actor


levels.new_level("/Game/Maps/Munich")
for mesh in bring("munich"):
    stand(mesh, 0, 0, 0, 0, "City")
spot = json.load(open(SOURCE + "car_spot.json"))
for mesh in bring("car"):
    stand(mesh, spot["x"], spot["y"], 0, spot["yaw"], "Car")

sun = put(unreal.DirectionalLight, z=5000, yaw=-140, pitch=-38, label="Sun")
sun.light_component.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
sun.light_component.set_editor_property("intensity", 75000.0)
sun.light_component.set_editor_property("atmosphere_sun_light", True)
put(unreal.SkyAtmosphere, label="Atmosphere")
sky = put(unreal.SkyLight, z=5000, label="Sky light")
sky.light_component.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
sky.light_component.set_editor_property("real_time_capture", True)
put(unreal.ExponentialHeightFog, label="Haze").component.set_editor_property("fog_density", 0.004)
put(unreal.VolumetricCloud, label="Clouds")
put(unreal.PostProcessVolume, label="Picture").set_editor_property("unbound", True)

trunk, crown = (unreal.load_asset(f"/Engine/BasicShapes/{n}.{n}") for n in ("Cylinder", "Sphere"))
for number, tree in enumerate(json.load(open(SOURCE + "spots.json"))["trees"]):
    x, y, height = tree["x"], tree["y"], tree["height"]
    stand(trunk, x, y, height * 0.2, 0, f"Trunk {number}", (0.3, 0.3, height * 0.4 / 100))
    stand(
        crown,
        x,
        y,
        height * 0.68,
        0,
        f"Crown {number}",
        (height * 0.0055, height * 0.0055, height * 0.0065),
    )
levels.save_current_level()
unreal.log("MUNICH scene saved")
