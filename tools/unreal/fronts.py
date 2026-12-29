"""Puts the new city, the house fronts, street lamps and traffic lights in /Game/Maps/Munich. Can be run again."""

import json
import math
import os
import random
import time

import unreal

SOURCE = os.path.expanduser("~/webots-bench/unreal-src/out/unreal/")
NANITE = "nonanite" not in unreal.SystemLibrary.get_command_line().lower()
edit, library = unreal.MaterialEditingLibrary, unreal.EditorAssetLibrary
actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
levels = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
parts = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
tools = unreal.AssetToolsHelpers.get_asset_tools()
note = lambda text: unreal.log("MUNICH " + text)


def bring(name, folder):
    if library.does_directory_exist(folder):
        library.delete_directory(folder)
    task = unreal.AssetImportTask()
    for key, value in dict(
        filename=SOURCE + name + ".glb",
        destination_path=folder,
        automated=True,
        replace_existing=True,
        save=True,
    ).items():
        task.set_editor_property(key, value)
    tools.import_asset_tasks([task])
    found = [
        a
        for a in map(library.load_asset, library.list_assets(folder))
        if isinstance(a, unreal.StaticMesh)
    ]
    for mesh in found:
        settings = mesh.get_editor_property("nanite_settings")
        settings.set_editor_property("enabled", NANITE)
        mesh.set_editor_property("nanite_settings", settings)
        library.save_loaded_asset(mesh)
        box = mesh.get_bounding_box()
        low, high = box.min, box.max
        note(
            f"{name}: x {low.x:.0f}..{high.x:.0f} y {low.y:.0f}..{high.y:.0f} z {low.z:.0f}..{high.z:.0f} cm, "
            f"slots {[str(s.material_slot_name) for s in mesh.static_materials]}"
        )
    return found


def base():
    """One material for everything plain: a colour, how rough, how much light of its own."""
    path = "/Game/Looks/Plain"
    if library.does_asset_exist(path):
        return library.load_asset(path)
    made = tools.create_asset("Plain", "/Game/Looks", unreal.Material, unreal.MaterialFactoryNew())
    color = edit.create_material_expression(made, unreal.MaterialExpressionVectorParameter)
    color.set_editor_property("parameter_name", "Color")
    edit.connect_material_property(color, "", unreal.MaterialProperty.MP_BASE_COLOR)
    rough = edit.create_material_expression(made, unreal.MaterialExpressionScalarParameter)
    rough.set_editor_property("parameter_name", "Rough")
    rough.set_editor_property("default_value", 0.9)
    edit.connect_material_property(rough, "", unreal.MaterialProperty.MP_ROUGHNESS)
    made.set_editor_property("used_with_instanced_static_meshes", True)
    made.set_editor_property("used_with_nanite", True)
    edit.recompile_material(made)
    library.save_asset(path)
    return made


def look(name, color, rough):
    name = name.replace(" ", "_")
    path = "/Game/Looks/" + name
    made = (
        library.load_asset(path)
        if library.does_asset_exist(path)
        else tools.create_asset(
            name,
            "/Game/Looks",
            unreal.MaterialInstanceConstant,
            unreal.MaterialInstanceConstantFactoryNew(),
        )
    )
    edit.set_material_instance_parent(made, plain)
    edit.set_material_instance_vector_parameter_value(made, "Color", unreal.LinearColor(*color, 1))
    edit.set_material_instance_scalar_parameter_value(made, "Rough", rough)
    library.save_asset(path)
    return made


def many(label, mesh, looks, places):
    """One actor with one instanced component; places are x, y, z, yaw, scale x, y, z."""
    actor = actors.spawn_actor_from_class(unreal.Actor, unreal.Vector(0, 0, 0))
    actor.set_actor_label("Kit " + label)
    root = parts.k2_gather_subobject_data_for_instance(actor)[0]
    handle, reason = parts.add_new_subobject(
        unreal.AddNewSubobjectParams(
            parent_handle=root, new_class=unreal.InstancedStaticMeshComponent
        )
    )
    if str(reason):
        raise RuntimeError(f"{label}: {reason}")
    part = unreal.SubobjectDataBlueprintFunctionLibrary.get_object(
        parts.k2_find_subobject_data_from_handle(handle)
    )
    part.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
    part.set_static_mesh(mesh)
    for number, material in enumerate(looks):
        part.set_material(number, material)
    part.add_instances(
        [
            unreal.Transform(
                unreal.Vector(x, y, z),
                unreal.Rotator(roll=0, pitch=0, yaw=yaw),
                unreal.Vector(a, b, c),
            )
            for x, y, z, yaw, a, b, c in places
        ],
        False,
        True,
    )
    if part.get_instance_count() != len(places):
        raise RuntimeError(
            f"{label}: {part.get_instance_count()} instances instead of {len(places)}"
        )
    return len(places)


def ahead(spot, along, up, *scale):
    turn = math.radians(spot["yaw"])
    return (
        spot["x"] + along * math.cos(turn),
        spot["y"] + along * math.sin(turn),
        up,
        spot["yaw"],
        *scale,
    )


began = time.time()
levels.load_level("/Game/Maps/Munich")
gone = [
    a
    for a in actors.get_all_level_actors()
    if a.get_actor_label().startswith(("Kit ", "City", "Crown", "Trunk", "Parked"))
    or isinstance(a, (unreal.CameraActor, unreal.SceneCapture2D))
]
for actor in gone:
    actors.destroy_actor(actor)
for mesh in bring("lod2/houses", "/Game/city") + bring("lod2/ground", "/Game/ground"):
    city = actors.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector(0, 0, 0))
    city.set_actor_label("City")
    city.static_mesh_component.set_static_mesh(mesh)

if library.does_directory_exist("/Game/munich"):
    library.delete_directory("/Game/munich")
plain = base()
looks = {
    "facade trim": ((0.86, 0.84, 0.78), 0.9),
    "facade stone": ((0.5, 0.48, 0.45), 0.9),
    "window frame": ((0.9, 0.9, 0.88), 0.4),
    "shop frame": ((0.07, 0.08, 0.08), 0.4),
    "door wood": ((0.2, 0.11, 0.06), 0.5),
    "blind": ((0.78, 0.76, 0.7), 0.9),
    "window glass": ((0.03, 0.04, 0.05), 0.05),
    "lamp pole": ((0.3, 0.32, 0.33), 0.5),
    "light box": ((0.07, 0.08, 0.08), 0.6),
    "red": ((0.5, 0.02, 0.01), 0.3),
    "amber": ((0.5, 0.22, 0.01), 0.3),
    "green": ((0.01, 0.35, 0.1), 0.3),
}
looks = {name: look(name, *how) for name, how in looks.items()}
data = json.load(open(SOURCE + "lod2/facades.json"))
kit, total = {}, 0
for front in data["fronts"]:
    piece, color, tint = front["piece"], front["color"], front["tint"]
    if piece not in kit:
        kit[piece] = bring(
            ("lod2/" if piece == "string_course" else "kit/") + piece, "/Game/kit/" + piece
        )[0]
    own = looks | {"facade plaster": look(f"plaster {tint}", color, 0.9)}
    slots = [str(s.material_slot_name).replace("_", " ") for s in kit[piece].static_materials]
    total += many(
        f"{piece} {tint}",
        kit[piece],
        [own[s] for s in slots],
        [(x, y, z, yaw, wide, 1, high) for x, y, yaw, z, wide, high in front["spots"]],
    )
note(f"{total} pieces of house front, Nanite {NANITE}")

spots = json.load(open(SOURCE + "lod2/spots.json"))
rod, ball, cube = (
    unreal.load_asset(f"/Engine/BasicShapes/{n}.{n}") for n in ("Cylinder", "Sphere", "Cube")
)
lamps, lights = spots["street_lamps"], spots["traffic_lights"]
many("lamp poles", rod, [looks["lamp pole"]], [ahead(s, 0, 300, 0.14, 0.14, 6) for s in lamps])
many("lamp arms", cube, [looks["lamp pole"]], [ahead(s, 70, 600, 1.5, 0.07, 0.07) for s in lamps])
many("lamp heads", cube, [looks["lamp pole"]], [ahead(s, 140, 595, 0.6, 0.24, 0.12) for s in lamps])
many("light poles", rod, [looks["light box"]], [ahead(s, 0, 170, 0.12, 0.12, 3.4) for s in lights])
many(
    "light boxes", cube, [looks["light box"]], [ahead(s, 15, 290, 0.2, 0.32, 0.95) for s in lights]
)
for name, up in (("red", 320), ("amber", 290), ("green", 260)):
    many("light " + name, ball, [looks[name]], [ahead(s, 24, up, 0.1, 0.2, 0.2) for s in lights])


def leaves():
    """Thin leaves: seen from both sides, with the sun shining through, each in its own green."""
    path = "/Game/Looks/TreeLeaves"
    made = (
        library.load_asset(path)
        if library.does_asset_exist(path)
        else tools.create_asset(
            "TreeLeaves", "/Game/Looks", unreal.Material, unreal.MaterialFactoryNew()
        )
    )
    edit.delete_all_material_expressions(made)
    made.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_TWO_SIDED_FOLIAGE)
    made.set_editor_property("two_sided", True)
    where = edit.create_material_expression(made, unreal.MaterialExpressionTextureCoordinate)
    for output, code in (
        (
            "BASE_COLOR",
            "return lerp(float3(0.035, 0.075, 0.012), float3(0.085, 0.13, 0.025), U.x) * lerp(0.55, 1, U.y);",
        ),
        (
            "SUBSURFACE_COLOR",
            "return lerp(float3(0.07, 0.14, 0.01), float3(0.15, 0.2, 0.02), U.x) * lerp(0.4, 1, U.y);",
        ),
    ):
        slot = unreal.CustomInput()
        slot.set_editor_property("input_name", "U")
        node = edit.create_material_expression(made, unreal.MaterialExpressionCustom)
        for key, value in dict(
            code=code, output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT3, inputs=[slot]
        ).items():
            node.set_editor_property(key, value)
        edit.connect_material_expressions(where, "", node, "U")
        edit.connect_material_property(node, "", getattr(unreal.MaterialProperty, "MP_" + output))
    rough = edit.create_material_expression(made, unreal.MaterialExpressionConstant)
    rough.set_editor_property("r", 0.6)
    edit.connect_material_property(rough, "", unreal.MaterialProperty.MP_ROUGHNESS)
    made.set_editor_property("used_with_instanced_static_meshes", True)
    made.set_editor_property("used_with_nanite", True)
    edit.recompile_material(made)
    library.save_asset(path)
    return made


pick = random.Random(5)
green, bark = leaves(), look("tree bark", (0.11, 0.085, 0.06), 0.95)
places = [[], [], []]
for tree in spots["trees"]:
    size = tree["height"] / 1000 * pick.uniform(0.9, 1.15)
    places[pick.choice((0, 0, 1, 2))].append(
        (
            tree["x"],
            tree["y"],
            0,
            pick.uniform(0, 360),
            size * pick.uniform(0.9, 1.1),
            size * pick.uniform(0.9, 1.1),
            size,
        )
    )
for number, spot in enumerate(places):
    mesh = bring(f"trees/tree{number}", f"/Game/trees/tree{number}")[0]
    settings = mesh.get_editor_property("nanite_settings")
    try:  # far away, fewer leaves must cover as much as many
        settings.set_editor_property(
            "shape_preservation", unreal.NaniteShapePreservation.PRESERVE_AREA
        )
        mesh.set_editor_property("nanite_settings", settings)
        library.save_loaded_asset(mesh)
    except Exception as problem:
        note(f"the crowns may look thin far away: {problem!r}")
    slots = [str(s.material_slot_name) for s in mesh.static_materials]
    many(f"trees {number}", mesh, [green if s == "leaves" else bark for s in slots], spot)
note(f"{sum(map(len, places))} trees")

for name in ("body", "wheel0", "wheel1", "wheel2", "wheel3"):
    bring("car/" + name, "/Game/loose/" + name)
whole = unreal.load_asset("/Game/car/car/StaticMeshes/car")
settings = whole.get_editor_property("nanite_settings")
settings.set_editor_property("enabled", NANITE)
whole.set_editor_property("nanite_settings", settings)
library.save_loaded_asset(whole)
paint = [str(s.material_slot_name) for s in whole.static_materials].index("paint")
paints = []
for number, color in enumerate(
    (
        (0.02, 0.02, 0.025),
        (0.12, 0.13, 0.14),
        (0.45, 0.46, 0.48),
        (0.75, 0.75, 0.73),
        (0.03, 0.06, 0.15),
        (0.3, 0.02, 0.02),
        (0.06, 0.09, 0.08),
    )
):
    path = f"/Game/Looks/parked_{number}"
    made = (
        library.load_asset(path)
        if library.does_asset_exist(path)
        else tools.create_asset(
            f"parked_{number}",
            "/Game/Looks",
            unreal.MaterialInstanceConstant,
            unreal.MaterialInstanceConstantFactoryNew(),
        )
    )
    edit.set_material_instance_parent(made, unreal.load_asset("/Game/Looks/CarPaint"))
    edit.set_material_instance_vector_parameter_value(made, "Color", unreal.LinearColor(*color, 1))
    library.save_asset(path)
    paints.append(made)
parked = json.load(open(SOURCE + "lod2/parked.json"))
for number, car in enumerate(parked):
    actor = actors.spawn_actor_from_class(
        unreal.StaticMeshActor,
        unreal.Vector(car["x"], car["y"], 0),
        unreal.Rotator(roll=0, pitch=0, yaw=car["yaw"] + pick.uniform(-1, 1)),
    )
    actor.set_actor_label(f"Parked {number}")
    actor.static_mesh_component.set_static_mesh(whole)
    actor.static_mesh_component.set_material(paint, pick.choices(paints, (5, 5, 4, 4, 2, 1, 1))[0])
note(f"{len(parked)} parked cars")
if not levels.save_current_level():
    raise RuntimeError("the map was not saved")
note(f"fronts saved after {time.time() - began:.0f} s")
