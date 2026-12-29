"""Follows the simulator: puts the cars where it says, and sends back what two cameras see.

The protocol is in src/vehicle_sim/unreal_link.py. Runs inside the Unreal editor, which stays open:

    Scripts/ue.sh follow "-ExecCmds=py Scripts/follow.py" -RenderOffscreen

A thread talks to the simulator. Unreal's own objects are only touched in ``tick``, between two
drawings of the editor. The level is never saved. A line that starts with MUNICH says every ten
seconds how fast it is; making the file ``Saved/stop-follow`` ends it.
"""

import json
import math
import os
import queue
import shutil
import socket
import tempfile
import threading
import time

import unreal

PORT = 7830
QUALITY = 85
SPLIT = "FOLLOW_SPLIT" in os.environ  # only for measuring: it costs a little time
STOP = os.path.expanduser("~/webots-bench/unreal/Munich/Saved/stop-follow")
SPOTS = json.load(open(os.path.expanduser("~/webots-bench/unreal-src/out/unreal/lod2/spots.json")))[
    "traffic_lights"
]
LAMPS = {"red": (320, (30, 0.6, 0.3)), "yellow": (290, (30, 12, 0.3)), "green": (260, (0.8, 22, 6))}
WHEELS = json.load(open(os.path.expanduser("~/webots-bench/unreal-src/out/unreal/car/wheels.json")))
RENEW, WARM = (
    75,
    5,
)  # after how many moments one of the cameras is replaced, and its first pictures that nobody sees
ROOM = tempfile.mkdtemp(prefix="munich-follow-")
edit, library = unreal.MaterialEditingLibrary, unreal.EditorAssetLibrary
actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
levels = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
tools = unreal.AssetToolsHelpers.get_asset_tools()
note = lambda text: unreal.log("MUNICH " + text)


class Talk(threading.Thread):
    """The connection. Orders come in, answers go out; it touches nothing of Unreal."""

    def __init__(self):
        super().__init__(daemon=True)
        self.orders, self.answers, self.ending, self.number = queue.Queue(), queue.Queue(), False, 0
        self.start()

    def run(self):
        gone = 0
        while not self.ending:
            try:
                with socket.create_connection(("127.0.0.1", PORT), 2.0) as link:
                    link.settimeout(None)
                    link.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self.number += 1
                    sender = threading.Thread(
                        target=self.send, args=(link, self.number), daemon=True
                    )
                    sender.start()
                    with link.makefile("rb") as lines:
                        for number, line in enumerate(lines):
                            self.orders.put(
                                ("order" if number else "welcome", json.loads(line), self.number)
                            )
            except (OSError, ValueError):
                pass
            if self.number > gone:
                gone = self.number
                self.answers.put((gone, None, None))  # its sender may still be waiting
                self.orders.put(("gone", None, gone))
            time.sleep(1.0)

    def send(self, link, number):
        while True:
            to, time_s, files = self.answers.get()
            if to > number:  # for the next connection, which has its own sender
                self.answers.put((to, time_s, files))
                return
            if to == number and files is None:
                return
            pictures = {}
            for name, file in (files or {}).items():
                with open(file, "rb") as opened:
                    pictures[name] = opened.read()
                os.remove(file)
            if to < number:
                continue
            head = {"time_s": time_s, "pictures": {name: len(p) for name, p in pictures.items()}}
            try:
                link.sendall(json.dumps(head).encode() + b"\n" + b"".join(pictures.values()))
            except OSError:
                return


def material(name, shading=None, **outputs):
    """A plain material with the parameter Color; made once and kept in the project."""
    path = "/Game/Looks/" + name
    if library.does_asset_exist(path):
        return library.load_asset(path)
    made = tools.create_asset(name, "/Game/Looks", unreal.Material, unreal.MaterialFactoryNew())
    if shading is not None:
        made.set_editor_property("shading_model", shading)
    for output, value in outputs.items():
        if value is None:
            node = edit.create_material_expression(made, unreal.MaterialExpressionVectorParameter)
            node.set_editor_property("parameter_name", "Color")
        else:
            node = edit.create_material_expression(made, unreal.MaterialExpressionConstant)
            node.set_editor_property("r", value)
        edit.connect_material_property(
            node, "", getattr(unreal.MaterialProperty, "MP_" + output.upper())
        )
    made.set_editor_property("used_with_nanite", True)
    edit.recompile_material(made)
    library.save_loaded_asset(made)
    return made


def place(x=0, y=0, z=0, yaw=0, pitch=0):
    return unreal.Vector(x, y, z), unreal.Rotator(roll=0, pitch=pitch, yaw=yaw)


class Scene:
    def __init__(self, welcome):
        self.size = welcome["width"], welcome["height"]
        self.camera_at, self.made = welcome["camera_at"], []
        self.world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
        mesh, *wheels = (
            unreal.load_asset(f"/Game/loose/{n}/{n}/StaticMeshes/{n}")
            for n in ("body", "wheel0", "wheel1", "wheel2", "wheel3")
        )
        slots = [str(slot.material_slot_name) for slot in mesh.static_materials]
        self.cars, self.wheels, self.rolled, self.last, self.focus = [], [], [], [], None
        for color in welcome["colors"]:
            car = self.add(unreal.StaticMeshActor)
            part = car.static_mesh_component
            part.set_mobility(unreal.ComponentMobility.MOVABLE)
            part.set_static_mesh(mesh)
            look = part.create_dynamic_material_instance(slots.index("paint"), PAINT)
            look.set_vector_parameter_value(
                "Color", unreal.LinearColor(*(color or (0.02, 0.12, 0.42)), 1)
            )
            self.cars.append(car)
            self.wheels.append([self.wheel(part, *each) for each in zip(wheels, WHEELS)])
            self.rolled.append(0.0)
        ball = unreal.load_asset("/Engine/BasicShapes/Sphere.Sphere")
        self.lamps, self.lit = [], [None] * len(SPOTS)
        for light in SPOTS:
            turn, row = math.radians(light["yaw"]), {}
            for name, (up, _) in LAMPS.items():
                lamp = self.add(unreal.StaticMeshActor)
                part = lamp.static_mesh_component
                part.set_mobility(unreal.ComponentMobility.MOVABLE)
                part.set_static_mesh(ball)
                part.set_material(0, GLOW[name])
                part.set_cast_shadow(False)
                lamp.set_actor_location(
                    unreal.Vector(
                        light["x"] + 24 * math.cos(turn), light["y"] + 24 * math.sin(turn), up
                    ),
                    False,
                    True,
                )
                lamp.set_actor_scale3d(unreal.Vector(0.1, 0.2, 0.2))
                part.set_visibility(False)
                row[name] = part
            self.lamps.append(row)
        self.angles = {"camera": welcome["camera_angle"], "chase": 75}
        self.eyes = {name: self.eye(angle) for name, angle in self.angles.items()}
        self.time_s = self.yaw = None

    def add(self, kind):
        actor = actors.spawn_actor_from_class(kind, *place(z=-5000), True)
        self.made.append(actor)
        return actor

    def wheel(self, car, mesh, middle):
        actor, keep = self.add(unreal.StaticMeshActor), unreal.AttachmentRule.KEEP_RELATIVE
        part = actor.static_mesh_component
        part.set_mobility(unreal.ComponentMobility.MOVABLE)
        part.set_static_mesh(mesh)
        actor.attach_to_component(car, "", keep, keep, keep, False)
        part.set_relative_location(unreal.Vector(*middle), False, True)
        return part

    def eye(self, angle, target=None):
        target = target or unreal.RenderingLibrary.create_render_target2d(
            self.world, *self.size, unreal.TextureRenderTargetFormat.RTF_RGBA8
        )
        part = self.add(unreal.SceneCapture2D).capture_component2d
        for key, value in dict(
            texture_target=target,
            capture_every_frame=False,
            capture_on_movement=False,
            always_persist_rendering_state=True,
            capture_source=unreal.SceneCaptureSource.SCS_FINAL_COLOR_LDR,
            fov_angle=angle,
        ).items():
            part.set_editor_property(key, value)
        look = part.get_editor_property("post_process_settings")
        for key, value in dict(
            auto_exposure_method=unreal.AutoExposureMethod.AEM_MANUAL,
            auto_exposure_apply_physical_camera_exposure=True,
            camera_iso=100.0,
            camera_shutter_speed=125.0,
            depth_of_field_fstop=11.0,
            auto_exposure_bias=2.7,
            motion_blur_amount=0.0,
        ).items():
            look.set_editor_property("override_" + key, True)
            look.set_editor_property(key, value)
        part.set_editor_property("post_process_settings", look)
        return part

    def renew(self, name):
        """A new camera in place of the old one. Unreal 5.9 keeps more and more graphics memory for a camera
        while things move, several GB in a few minutes, and gives it back only when the camera goes and
        the garbage is collected, which happens at the end of the editor's frame."""
        old = self.eyes[name]
        actor = old.get_owner()
        new = self.eyes[name] = self.eye(self.angles[name], old.texture_target)
        new.get_owner().set_actor_transform(actor.get_actor_transform(), False, True)
        self.made.remove(actor)
        actors.destroy_actor(actor)
        for _ in range(WARM):  # its light needs a few pictures to settle
            new.capture_scene()
        unreal.SystemLibrary.collect_garbage()

    def show(self, order):
        for number, (car, (x, y, yaw)) in enumerate(zip(self.cars, order["cars"])):
            car.set_actor_location_and_rotation(*place(x, y, 0, yaw), False, True)
            if self.last:
                turn, (before_x, before_y, _) = math.radians(yaw), self.last[number]
                way = (x - before_x) * math.cos(turn) + (y - before_y) * math.sin(turn)
                if 0.1 < abs(way) < 5000:  # more is a jump to another place
                    self.rolled[number] = (
                        self.rolled[number] + math.degrees(way / WHEELS[0][2])
                    ) % 360
                    for wheel in self.wheels[number]:
                        wheel.set_relative_rotation(
                            unreal.Rotator(roll=0, pitch=-self.rolled[number], yaw=0), False, True
                        )
        self.last = order["cars"]
        for number, name in enumerate(order["lamps"][: len(self.lamps)]):
            if name != self.lit[number]:
                for each, part in self.lamps[number].items():
                    part.set_visibility(each == name)
                self.lit[number] = name
        focus = order.get("focus") or 0  # the car that carries both cameras
        jump, self.focus = focus != self.focus, focus
        x, y, yaw = order["cars"][focus]
        turn = math.radians(yaw)
        ahead, right, up = self.camera_at
        self.eyes["camera"].get_owner().set_actor_location_and_rotation(
            *place(
                x + ahead * math.cos(turn) - right * math.sin(turn),
                y + ahead * math.sin(turn) + right * math.cos(turn),
                up,
                yaw,
            ),
            False,
            True,
        )
        passed = order["time_s"] - self.time_s if self.time_s is not None else -1
        if (
            0 <= passed < 2 and not jump
        ):  # the second camera swings round a little later than the car
            self.yaw += ((yaw - self.yaw + 180) % 360 - 180) * (1 - math.exp(-passed / 0.5))
        else:
            self.yaw = yaw
        self.time_s = order["time_s"]
        turn = math.radians(self.yaw)
        self.eyes["chase"].get_owner().set_actor_location_and_rotation(
            *place(x - 700 * math.cos(turn), y - 700 * math.sin(turn), 250, self.yaw, -7),
            False,
            True,
        )

    def clear(self):
        for actor in self.made:
            actors.destroy_actor(actor)


class Follow:
    def __init__(self):
        self.talk, self.scene, self.waiting, self.serial, self.renewed, self.rest = (
            Talk(),
            None,
            None,
            0,
            0,
            0,
        )
        self.count, self.times, self.since = (
            0,
            {"place": 0.0, "draw": 0.0, "write": 0.0, "whole": 0.0},
            time.perf_counter(),
        )

    def tick(self, _):
        try:
            if os.path.exists(STOP):
                self.end()
            elif self.waiting is None:
                self.next()
            elif (
                time.perf_counter() - self.waiting["began"] > 30
            ):  # a slow computer is no reason to end
                note(f"no picture for 30 s, trying again without {sorted(self.waiting['left'])}")
                self.waiting = None
        except Exception as problem:
            unreal.log_error(f"MUNICH {problem!r}")
            self.end()

    def next(self):
        if self.rest:  # the garbage collection must not meet a picture that is still being written
            self.rest -= 1
            return
        if self.scene and self.serial - self.renewed >= RENEW:
            self.renewed, self.rest = self.serial, 2
            names = list(self.scene.eyes)
            self.scene.renew(names[self.serial // RENEW % len(names)])
            return
        order = None
        while not self.talk.orders.empty():
            kind, content, number = self.talk.orders.get_nowait()
            if kind == "order":
                order, to = content, number
                continue
            order = None
            if self.scene:
                self.scene.clear()
                self.scene = None
            if kind == "welcome":
                self.scene = Scene(content)
                note(
                    f"connected: {len(content['colors'])} cars, {content['width']}x{content['height']}"
                )
            else:
                note("the simulator has gone; waiting for it")
        if order is None or self.scene is None:
            return
        began = time.perf_counter()
        self.scene.show(order)
        placed = time.perf_counter()
        self.serial += 1
        self.waiting = {
            "began": began,
            "to": to,
            "serial": self.serial,
            "time_s": order["time_s"],
            "left": set(self.scene.eyes),
            "files": {},
            "keep": [],
        }
        for eye in self.scene.eyes.values():
            eye.capture_scene()
        if SPLIT:  # waits until the graphics chip is done, so that "draw" and "write" are apart
            for eye in self.scene.eyes.values():
                unreal.RenderingLibrary.read_render_target_pixel(
                    self.scene.world, eye.texture_target, 5, 5
                )
        for name, eye in self.scene.eyes.items():
            # Reading back and compressing happen beside the editor; ``written`` hears when it is done.
            file = os.path.join(ROOM, f"{name}-{self.serial}.jpg")
            self.waiting["files"][name] = file
            how = unreal.ImageWriteOptions()
            how.set_editor_property("format", unreal.DesiredImageFormat.JPG)
            how.set_editor_property("compression_quality", QUALITY)
            how.set_editor_property("overwrite_file", True)
            how.set_editor_property("async_", True)
            heard = how.on_complete
            heard.bind_callable(self.hear(name, self.serial))
            self.waiting["keep"] += [
                how,
                heard,
            ]  # or Unreal may clear them away before they are called
            unreal.ImageWriteBlueprintLibrary.export_to_disk(eye.texture_target, file, how)
        self.waiting["asked"] = time.perf_counter()
        self.times["place"] += placed - began
        self.times["draw"] += self.waiting["asked"] - placed

    def hear(self, name, serial):
        def heard(fine):
            if self.waiting and self.waiting["serial"] == serial:
                self.written(name, fine)

        return heard

    def written(self, name, fine):
        if not fine:
            unreal.log_error(f"MUNICH could not write the picture {name}")
            self.waiting = None
            return
        self.waiting["left"].discard(name)
        if self.waiting["left"]:
            return
        now, done, self.waiting = time.perf_counter(), self.waiting, None
        self.talk.answers.put((done["to"], done["time_s"], done["files"]))
        self.times["write"] += now - done["asked"]
        self.times["whole"] += now - done["began"]
        if now - done["began"] > 1:
            note(f"one slow moment: {now - done['began']:.1f} s")
        self.count += 1
        if now - self.since > 10:
            count, self.count = self.count, 0
            each = ", ".join(
                f"{key} {value / count * 1000:.1f}" for key, value in self.times.items()
            )
            note(f"{count / (now - self.since):.1f} moments a second; ms for each: {each}")
            self.times, self.since = dict.fromkeys(self.times, 0.0), now

    def end(self):
        unreal.unregister_slate_post_tick_callback(HANDLE)
        self.talk.ending = True
        shutil.rmtree(ROOM, ignore_errors=True)
        note("follow ends")
        unreal.SystemLibrary.quit_editor()


levels.load_level("/Game/Maps/Munich")
if os.path.exists(STOP):
    os.remove(STOP)
for actor in actors.get_all_level_actors():
    if actor.get_actor_label() in ("Car", "Kit light red", "Kit light amber", "Kit light green"):
        actors.destroy_actor(actor)  # only here: the level is not saved
levels.editor_set_viewport_realtime(False)  # the editor's own window need not be drawn
for command in ("Slate.bAllowThrottling 0", "t.MaxFPS 120", "r.VSync 0"):
    unreal.SystemLibrary.execute_console_command(None, command)
PAINT = material(
    "CarPaint",
    unreal.MaterialShadingModel.MSM_CLEAR_COAT,
    base_color=None,
    metallic=0.35,
    roughness=0.35,
    custom_data0=1.0,
    custom_data1=0.04,
)
GLOW = {}
for lamp_name, (_, light_color) in LAMPS.items():
    GLOW[lamp_name] = material(
        "Glow_" + lamp_name, unreal.MaterialShadingModel.MSM_UNLIT, emissive_color=None
    )
    edit_node = unreal.MaterialEditingLibrary.get_material_default_vector_parameter_value(
        GLOW[lamp_name], "Color"
    )
    if edit_node.r != light_color[0]:
        world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
        shine = unreal.MaterialLibrary.create_dynamic_material_instance(world, GLOW[lamp_name])
        shine.set_vector_parameter_value(
            "Color", unreal.LinearColor(*(v * 90 for v in light_color), 1)
        )
        GLOW[lamp_name] = shine
FOLLOW = Follow()
HANDLE = unreal.register_slate_post_tick_callback(FOLLOW.tick)
note("ready, looking for the simulator")
