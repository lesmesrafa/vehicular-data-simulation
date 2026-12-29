"""Takes three pictures, from behind the car, its bonnet and the pavement, and times a camera. Runs inside the Unreal editor."""

import json
import math
import os
import time

import unreal

FOLDER = os.path.expanduser("~/webots-bench/unreal/Munich/Pictures/")
spot = json.load(open(os.path.expanduser("~/webots-bench/unreal-src/out/unreal/car_spot.json")))
actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)


def camera(name, ahead, up, pitch, fov, right=0, turn=0):
    yaw = math.radians(spot["yaw"])
    place = unreal.Vector(
        spot["x"] + ahead * math.cos(yaw) - right * math.sin(yaw),
        spot["y"] + ahead * math.sin(yaw) + right * math.cos(yaw),
        up,
    )
    actor = actors.spawn_actor_from_class(
        unreal.CameraActor, place, unreal.Rotator(roll=0, pitch=pitch, yaw=spot["yaw"] + turn)
    )
    actor.set_actor_label(name)
    actor.camera_component.set_editor_property("field_of_view", fov)
    actor.camera_component.set_editor_property("aspect_ratio", 1280 / 720)
    return actor


def steps():
    """One step for each time the editor draws; each yield says how many draws to wait."""
    unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).load_level("/Game/Maps/Munich")
    unreal.SystemLibrary.execute_console_command(None, "r.ScreenPercentage 100")
    for name, view in (
        ("pavement", (0, 170, 6, 75, 900, 14)),
        ("behind", (-935, 250, -4, 70)),
        ("bonnet", (90, 135, -2, 80)),
    ):
        eye = camera(name, *view)
        editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
        editor.set_level_viewport_camera_info(eye.get_actor_location(), eye.get_actor_rotation())
        yield 60
        unreal.AutomationLibrary.finish_loading_before_screenshot()
        yield 240
        task = unreal.AutomationLibrary.take_high_res_screenshot(
            1280, 720, FOLDER + name + ".png", eye
        )
        while not task.is_task_done():
            yield 5
        yield 30
    # A camera for the stream would draw into a texture and read it back: time that, with the read forcing the end.
    world = editor.get_editor_world()
    size = unreal.RenderingLibrary.create_render_target2d(
        world, 1280, 720, unreal.TextureRenderTargetFormat.RTF_RGBA8
    )
    lens = actors.spawn_actor_from_class(
        unreal.SceneCapture2D, eye.get_actor_location(), eye.get_actor_rotation()
    )
    part = lens.capture_component2d
    for key, value in dict(
        texture_target=size,
        capture_every_frame=False,
        capture_on_movement=False,
        always_persist_rendering_state=True,
        capture_source=unreal.SceneCaptureSource.SCS_FINAL_COLOR_LDR,
        fov_angle=80,
    ).items():
        part.set_editor_property(key, value)
    # Fixed exposure, as for a sunny day: a camera that draws only when asked does not adapt its eye.
    look = part.get_editor_property("post_process_settings")
    for key, value in dict(
        auto_exposure_method=unreal.AutoExposureMethod.AEM_MANUAL,
        auto_exposure_apply_physical_camera_exposure=True,
        camera_iso=100.0,
        camera_shutter_speed=125.0,
        depth_of_field_fstop=11.0,
        auto_exposure_bias=0.0,
    ).items():
        look.set_editor_property("override_" + key, True)
        look.set_editor_property(key, value)
    for stops in (3,):
        look.set_editor_property("auto_exposure_bias", float(stops))
        part.set_editor_property("post_process_settings", look)
        times = []
        for _ in range(90):
            begin = time.perf_counter()
            part.capture_scene()
            pixel = unreal.RenderingLibrary.read_render_target_pixel(world, size, 640, 500)
            times.append((time.perf_counter() - begin) * 1000)
            yield 1
        times = sorted(times[30:])
        unreal.log(
            f"MUNICH camera picture, {stops} stops: median {times[30]:.1f} ms, slowest {times[-1]:.1f} ms, pixel {pixel.r} {pixel.g} {pixel.b}"
        )
        unreal.RenderingLibrary.export_render_target(world, size, FOLDER, f"camera{stops}.png")
    unreal.log("MUNICH pictures done")
    unreal.SystemLibrary.quit_editor()


plan, wait = steps(), 30


def tick(_):
    global wait
    wait -= 1
    if wait > 0:
        return
    try:
        wait = next(plan)
    except StopIteration:
        unreal.unregister_slate_post_tick_callback(handle)
    except Exception as problem:
        unreal.log_error(f"MUNICH {problem!r}")
        unreal.unregister_slate_post_tick_callback(handle)
        unreal.SystemLibrary.quit_editor()


handle = unreal.register_slate_post_tick_callback(tick)
