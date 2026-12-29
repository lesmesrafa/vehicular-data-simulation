"""Less exposure, and colours for the stand-in trees. Runs once, inside the Unreal editor."""

import unreal

edit = unreal.MaterialEditingLibrary
actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
levels = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
levels.load_level("/Game/Maps/Munich")


def plain(name, color):
    path = "/Game/Looks/" + name
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        return unreal.load_asset(path)
    made = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
        name, "/Game/Looks", unreal.Material, unreal.MaterialFactoryNew()
    )
    node = edit.create_material_expression(made, unreal.MaterialExpressionConstant3Vector)
    node.set_editor_property("constant", unreal.LinearColor(*color, 1))
    edit.connect_material_property(node, "", unreal.MaterialProperty.MP_BASE_COLOR)
    rough = edit.create_material_expression(made, unreal.MaterialExpressionConstant)
    rough.set_editor_property("r", 0.95)
    edit.connect_material_property(rough, "", unreal.MaterialProperty.MP_ROUGHNESS)
    edit.recompile_material(made)
    unreal.EditorAssetLibrary.save_asset(path)
    return made


leaves, bark, count = plain("Leaves", (0.045, 0.1, 0.02)), plain("Bark", (0.06, 0.04, 0.025)), 0
for actor in actors.get_all_level_actors():
    label = actor.get_actor_label()
    if label.startswith(("Crown", "Trunk")):
        actor.static_mesh_component.set_material(0, leaves if label[0] == "C" else bark)
        count += 1
    elif label == "Picture":
        look = actor.get_editor_property("settings")
        look.set_editor_property("override_auto_exposure_bias", True)
        look.set_editor_property("auto_exposure_bias", 0.0)
        actor.set_editor_property("settings", look)
levels.save_current_level()
unreal.log(f"MUNICH polished, {count} pieces of tree")
