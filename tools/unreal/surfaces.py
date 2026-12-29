"""Gives the city real surfaces: textures at their true size, laid out in world space. Can be run again.

The slabs are turned to run along Ludwigstrasse; other streets share that direction for now.
"""

import json
import math
import os

import unreal

SOURCE = os.path.expanduser("~/webots-bench/munich-data/textures/")
spot = json.load(open(os.path.expanduser("~/webots-bench/unreal-src/out/unreal/car_spot.json")))
PLASTER = [
    [min(c * shade, 1.0) for c in color]
    for color in (
        (0.96, 0.90, 0.76),
        (0.93, 0.80, 0.58),
        (0.95, 0.94, 0.90),
        (0.86, 0.72, 0.62),
        (0.80, 0.84, 0.76),
        (0.90, 0.84, 0.72),
    )
    for shade in (0.88, 0.97, 1.05)
]
edit, library = unreal.MaterialEditingLibrary, unreal.EditorAssetLibrary
actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
levels = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
tools = unreal.AssetToolsHelpers.get_asset_tools()
SAMPLE, KIND, OUT = (
    unreal.MaterialExpressionTextureSampleParameter2D,
    unreal.MaterialSamplerType,
    unreal.MaterialProperty,
)
KINDS = {
    "diff": KIND.SAMPLERTYPE_COLOR,
    "nor": KIND.SAMPLERTYPE_NORMAL,
    "rough": KIND.SAMPLERTYPE_LINEAR_GRAYSCALE,
}


def pictures(name, files):
    made = {}
    for kind, file in files.items():
        path = f"/Game/Textures/{name}_{kind}"
        if not library.does_asset_exist(path):
            task = unreal.AssetImportTask()
            for key, value in dict(
                filename=SOURCE + file,
                destination_path="/Game/Textures",
                destination_name=f"{name}_{kind}",
                automated=True,
                save=False,
            ).items():
                task.set_editor_property(key, value)
            tools.import_asset_tasks([task])
        texture = library.load_asset(path)
        texture.set_editor_property("srgb", kind == "diff")
        texture.set_editor_property(
            "compression_settings",
            {
                "diff": unreal.TextureCompressionSettings.TC_DEFAULT,
                "nor": unreal.TextureCompressionSettings.TC_NORMALMAP,
                "rough": unreal.TextureCompressionSettings.TC_GRAYSCALE,
            }[kind],
        )
        library.save_loaded_asset(texture)
        made[kind] = texture
    return made


def haven(name):
    return pictures(
        name,
        {
            "diff": f"{name}/{name}_diff.jpg",
            "nor": f"{name}/{name}_nor_dx.jpg",
            "rough": f"{name}/{name}_rough.jpg",
        },
    )


class Graph:
    def __init__(self, name):
        path = "/Game/Looks/" + name
        self.new = not library.does_asset_exist(path)
        self.made = (
            tools.create_asset(name, "/Game/Looks", unreal.Material, unreal.MaterialFactoryNew())
            if self.new
            else library.load_asset(path)
        )
        edit.delete_all_material_expressions(self.made)

    def node(self, kind, **settings):
        made = edit.create_material_expression(self.made, kind)
        for key, value in settings.items():
            made.set_editor_property(key, value)
        return made

    def number(self, name, value):
        return self.node(
            unreal.MaterialExpressionScalarParameter, parameter_name=name, default_value=value
        )

    def color(self, name, value):
        return self.node(
            unreal.MaterialExpressionVectorParameter,
            parameter_name=name,
            default_value=unreal.LinearColor(*value, 1),
        )

    def picture(self, name, kind, texture, uv, blur=None, level=None):
        """With blur, a fixed small copy of the picture: only its large patches, not its grain."""
        made = self.node(SAMPLE, parameter_name=name, texture=texture, sampler_type=KINDS[kind])
        if blur is not None:
            made.set_editor_property("mip_value_mode", unreal.TextureMipValueMode.TMVM_MIP_LEVEL)
            made.set_editor_property("const_mip_value", blur)
        if level is not None:
            made.set_editor_property("mip_value_mode", unreal.TextureMipValueMode.TMVM_MIP_LEVEL)
            if not any(
                edit.connect_material_expressions(level, "", made, pin)
                for pin in ("MipLevel", "MipValue", "Level")
            ):
                raise RuntimeError(
                    f"no pin for the mip level, only {edit.get_material_expression_input_names(made)}"
                )
        edit.connect_material_expressions(uv, "", made, "UVs")
        return made

    def code(self, size, code, **inputs):
        kinds = {
            1: unreal.CustomMaterialOutputType.CMOT_FLOAT1,
            2: unreal.CustomMaterialOutputType.CMOT_FLOAT2,
            3: unreal.CustomMaterialOutputType.CMOT_FLOAT3,
        }
        slots = [unreal.CustomInput() for _ in inputs]
        for slot, name in zip(slots, inputs):
            slot.set_editor_property("input_name", name)
        made = self.node(
            unreal.MaterialExpressionCustom, code=code, output_type=kinds[size], inputs=slots
        )
        for name, node in inputs.items():
            if not edit.connect_material_expressions(node, "", made, name):
                raise RuntimeError(f"could not connect {name}")
        return made

    def plain(self, kind, a, b, **settings):
        """A built-in node with inputs A and B. Unlike custom code, it lets Nanite see how small a picture gets far away."""
        made = self.node(kind, **settings)
        for node, name in ((a, "A"), (b, "B")):
            if not edit.connect_material_expressions(node, "", made, name):
                raise RuntimeError(f"could not connect {name}")
        return made

    def turned(self, flat, right, down):
        """Two coordinates, measured along two directions."""
        return self.plain(
            unreal.MaterialExpressionAppendVector,
            self.plain(unreal.MaterialExpressionDotProduct, flat, right),
            self.plain(unreal.MaterialExpressionDotProduct, flat, down),
        )

    def pair(self, x, y):
        return self.node(unreal.MaterialExpressionConstant2Vector, r=x, g=y)

    def finish(self, color, rough, normal, world):
        edit.connect_material_property(color, "", OUT.MP_BASE_COLOR)
        edit.connect_material_property(rough, "", OUT.MP_ROUGHNESS)
        edit.connect_material_property(normal, "", OUT.MP_NORMAL)
        self.made.set_editor_property("tangent_space_normal", not world)
        self.made.set_editor_property("used_with_instanced_static_meshes", True)
        self.made.set_editor_property("used_with_nanite", True)
        edit.recompile_material(self.made)
        library.save_loaded_asset(self.made)
        return self.made


asphalt, wide, slabs, granite, plaster, clay = map(
    haven,
    (
        "asphalt_02",
        "aerial_asphalt_01",
        "concrete_pavement",
        "granite_tile_04",
        "white_plaster_02",
        "clay_roof_tiles_03",
    ),
)
grass = pictures(
    "grass",
    {
        k: f"Grass004/Grass004_2K-JPG_{f}.jpg"
        for k, f in (("diff", "Color"), ("nor", "NormalDX"), ("rough", "Roughness"))
    },
)
TURN = "float s, c; sincos(radians(Angle), s, c); "


def ground():
    g = Graph("Ground")
    place, angle = g.node(unreal.MaterialExpressionWorldPosition), g.number("Angle", spot["yaw"])
    size, share, blend = g.number("Size", 300), g.number("Variation", 0.6), g.number("Blend", 0)
    flat = g.node(unreal.MaterialExpressionComponentMask, r=True, g=True, b=False, a=False)
    edit.connect_material_expressions(place, "", flat, "")
    flat = g.plain(unreal.MaterialExpressionDivide, flat, size)
    turn = math.radians(spot["yaw"])
    uv = g.turned(
        flat, g.pair(math.cos(turn), math.sin(turn)), g.pair(-math.sin(turn), math.cos(turn))
    )
    other = g.turned(uv, g.pair(0.744, 0.558), g.pair(-0.558, 0.744))
    # The same place in the 30 m picture: its cracks and seams come back only every 30 m.
    broad = g.plain(unreal.MaterialExpressionDivide, flat, g.number("Broad", 10))
    far = g.code(2, "return P.xy / 3000;", P=place)
    large = g.code(
        2, "return float2(0.6 * P.x - 0.8 * P.y, 0.8 * P.x + 0.6 * P.y) / 11700;", P=place
    )
    big, bigger = (
        g.picture("Wide", "diff", wide["diff"], far, 5),
        g.picture("Wide", "diff", wide["diff"], large, 6),
    )
    # Around 1: how light this part of the street is, from an asphalt picture 30 m wide, twice.
    light = g.code(
        1,
        "return lerp(1, clamp(A.g / 0.12, 0.6, 1.5) * clamp(B.g / 0.12, 0.7, 1.4), Share);",
        A=big,
        B=bigger,
        Share=share,
    )
    pick = g.code(1, "return saturate((B.g / 0.12 - 0.85) * 4) * Blend;", B=bigger, Blend=blend)
    color = g.code(
        3,
        "float3 a = lerp(A.rgb, B.rgb, Pick); float3 w = W.rgb / 0.13; return lerp(Mean.rgb, a, Contrast) * lerp(1, w, Seams) * Tint.rgb * Light;",
        A=g.picture("Diff", "diff", asphalt["diff"], uv),
        B=g.picture("Diff", "diff", asphalt["diff"], other),
        Pick=pick,
        Tint=g.color("Tint", (1, 1, 1)),
        Mean=g.color("Mean", (0.1, 0.1, 0.09)),
        Contrast=g.number("Contrast", 1),
        Light=light,
        W=g.picture("Wide", "diff", wide["diff"], broad),
        Seams=g.number("Seams", 0),
    )
    normal = g.code(
        3,
        TURN
        + "float3 n = lerp(A, B, Pick); n.xy *= Deep; n = normalize(n); return normalize(float3(c, s, 0) * n.x + float3(-s, c, 0) * n.y + float3(0, 0, 1) * n.z);",
        A=g.picture("Nor", "nor", asphalt["nor"], uv),
        B=g.picture("Nor", "nor", asphalt["nor"], other),
        Pick=pick,
        Angle=angle,
        Deep=g.number("Deep", 1),
    )
    rough = g.code(
        1,
        "return saturate(A * lerp(1, 0.9, saturate(1 - Light)) + Add);",
        A=g.picture("Rough", "rough", asphalt["rough"], uv),
        Light=light,
        Add=g.number("Rougher", 0),
    )
    return g.finish(color, rough, normal, True)


def wall():
    g = Graph("Wall")
    place, facing = (
        g.node(unreal.MaterialExpressionWorldPosition),
        g.node(unreal.MaterialExpressionVertexNormalWS),
    )
    axis = "float3 t = abs(N.z) > 0.7 ? float3(1, 0, 0) : normalize(float3(-N.y, N.x, 0)); float3 v = abs(N.z) > 0.7 ? float3(0, 1, 0) : float3(0, 0, -1); "
    uv = g.code(
        2,
        axis + "return float2(dot(P, t), dot(P, v)) / Size;",
        P=place,
        N=facing,
        Size=g.number("Size", 100),
    )
    # How many points of the picture fall in one point of the screen.
    level = g.code(
        1,
        "float3 d = P - Eye; float far = length(d); float wide = far * 2 * View.ViewSizeAndInvSize.z / View.ViewToClip[0][0];"
        " return max(0, log2(wide * 2048 / Size / sqrt(max(abs(dot(N, d)) / far, 0.05))));",
        P=place,
        N=facing,
        Eye=g.node(unreal.MaterialExpressionCameraPositionWS),
        Size=g.number("Size", 100),
    )
    other = g.code(2, "return U / 7.3 + 0.17;", U=uv)
    near, far = (
        g.picture("Diff", "diff", plaster["diff"], uv, level=level),
        g.picture("Diff", "diff", plaster["diff"], other, 4),
    )
    color = g.code(
        3,
        "float a = A.g / 0.25, b = B.g / 0.25; float foot = lerp(0.72, 1, saturate(P.z / 130 + (b - 1) * 0.8));"
        " return Color.rgb * lerp(1, a, 0.18) * lerp(1, b, Share) * foot;",
        A=near,
        B=far,
        P=place,
        Color=g.color("Color", (0.8, 0.8, 0.8)),
        Share=g.number("Variation", 0.45),
    )
    normal = g.code(
        3,
        axis + "float3 n = A; n.xy *= Deep; return normalize(t * n.x + v * n.y + N * n.z);",
        N=facing,
        A=g.picture("Nor", "nor", plaster["nor"], uv, level=level),
        Deep=g.number("Deep", 0.5),
    )
    return g.finish(
        color, g.picture("Rough", "rough", plaster["rough"], uv, level=level), normal, True
    )


def roof():
    g = Graph("Roof")
    uv = g.node(unreal.MaterialExpressionTextureCoordinate, u_tiling=2.4 / 2.6, v_tiling=2.4 / 2.6)
    far = g.code(2, "return U / 9.7;", U=uv)
    color = g.code(
        3,
        "float3 a = lerp(A.rgb, dot(A.rgb, 0.333) * Slate.rgb, Dark); return a * lerp(1, clamp(B.g / 0.12, 0.5, 1.6), 0.6);",
        A=g.picture("Diff", "diff", clay["diff"], uv),
        B=g.picture("Wide", "diff", wide["diff"], far, 5),
        Slate=g.color("Slate", (0.75, 0.8, 0.85)),
        Dark=g.number("Dark", 0),
    )
    return g.finish(
        color,
        g.picture("Rough", "rough", clay["rough"], uv),
        g.picture("Nor", "nor", clay["nor"], uv),
        False,
    )


def look(name, parent, numbers=None, colors=None, pics=None):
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
    edit.clear_all_material_instance_parameters(made)
    edit.set_material_instance_parent(made, parent)
    for key, value in (numbers or {}).items():
        edit.set_material_instance_scalar_parameter_value(made, key, value)
    for key, value in (colors or {}).items():
        edit.set_material_instance_vector_parameter_value(made, key, unreal.LinearColor(*value, 1))
    for key, value in (pics or {}).items():
        edit.set_material_instance_texture_parameter_value(made, key.capitalize(), value)
    edit.update_material_instance(made)
    library.save_loaded_asset(made)
    return made


levels.load_level("/Game/Maps/Munich")
g, w, r = ground(), wall(), roof()
slots = {
    "roads": look(
        "road",
        g,
        {
            "Size": 700,
            "Blend": 0,
            "Variation": 0.5,
            "Contrast": 0.8,
            "Deep": 0.8,
            "Broad": 6.1,
            "Seams": 0.6,
        },
        {"Tint": (0.8, 0.82, 0.8), "Mean": (0.13, 0.12, 0.13)},
        wide,
    ),
    "sidewalks": look(
        "sidewalk", g, {"Size": 180, "Variation": 0.5}, {"Tint": (1.2, 1.47, 1.9)}, slabs
    ),
    "paved": look("paved", g, {"Size": 200, "Variation": 0.5}, {"Tint": (1.2, 1.55, 2.1)}, granite),
    "grass": look(
        "grass",
        g,
        {"Size": 140, "Blend": 1, "Variation": 0.5, "Rougher": 0.4},
        {"Tint": (0.7, 0.75, 0.7)},
        grass,
    ),
    "cycle_red": look(
        "cycle_red",
        g,
        {"Size": 700, "Variation": 0.5, "Contrast": 0.6, "Deep": 0.6},
        {"Tint": (2.4, 0.5, 0.42), "Mean": (0.13, 0.12, 0.13)},
        wide,
    ),
    "tiles": r,
    "dark_roofs": look("dark_roof", r, {"Dark": 1}),
    "flat_roofs": look(
        "flat_roof",
        g,
        {"Size": 210, "Variation": 0.8, "Contrast": 0.3, "Deep": 0.5},
        {"Tint": (1.6, 1.6, 1.55)},
        asphalt,
    ),
    "kerbs": look("kerb", w, {"Size": 60}, {"Color": (0.45, 0.45, 0.43)}, granite),
}
for number, color in enumerate(PLASTER):
    made = look(f"plaster_{number}", w, None, {"Color": [c * 0.68 for c in color]})
    slots[f"bare_walls_{number}"] = made
look("facade_trim", w, {"Variation": 0.3}, {"Color": (0.6, 0.58, 0.53)})
look("facade_stone", w, {"Size": 200, "Variation": 0.3}, {"Color": (0.36, 0.34, 0.31)}, granite)
for actor in actors.get_all_level_actors():
    if actor.get_actor_label() == "City":
        part = actor.static_mesh_component
        names = [str(s.material_slot_name) for s in part.static_mesh.static_materials]
        for number, name in enumerate(names):
            if name in slots:
                part.set_material(number, slots[name])
        unreal.log(
            f"MUNICH dressed {sorted(set(names) & set(slots))}, left {sorted(set(names) - set(slots))}"
        )
if not levels.save_current_level():
    raise RuntimeError("the map was not saved")
unreal.log("MUNICH surfaces saved")
