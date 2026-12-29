"""Camera and LiDAR of one car at a time, seen by Webots.

Webots and the program that talks to it run apart from the traffic, so that a slow picture never
holds up the signals: while Webots is busy with one moment, the moments in between are skipped.
"""

import contextlib
import io
import math
import multiprocessing
import os
import socket
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vehicle_sim import webots_world
from vehicle_sim.place import Place
from vehicle_sim.sumo import CAR_LENGTH_M

CAR_NAME = "sensor-car"
JPEG_QUALITY = 80


@dataclass(frozen=True, slots=True)
class Pose:
    """The centre of a car on the ground, in metres from the origin, and its heading."""

    x: float
    y: float
    yaw: float  # radians, 0 = east, counterclockwise


@dataclass(frozen=True, slots=True)
class Frame:
    """What the sensors saw at one moment."""

    time_s: float
    pose: Pose
    jpeg: bytes
    points: bytes  # x, y, z of each point as float32, from the LiDAR: forwards, left, up


def pose_of(x: float, y: float, heading_deg: float) -> Pose:
    """From the middle of the front bumper, which is where SUMO says that a car is."""
    yaw = math.radians(90.0 - heading_deg)
    back = CAR_LENGTH_M / 2
    return Pose(x - back * math.cos(yaw), y - back * math.sin(yaw), yaw)


def find_webots(home: Path | None = None) -> tuple[Path, Path]:
    """The folder of Webots and its program."""
    if home is None and "WEBOTS_HOME" in os.environ:
        home = Path(os.environ["WEBOTS_HOME"])
    places = [home] if home else [Path("/Applications/Webots.app"), Path("/usr/local/webots")]
    for place in places:
        place = place.expanduser().resolve()
        for program in (place / "Contents/MacOS/webots", place / "webots"):
            if program.is_file():
                return place, program
    raise FileNotFoundError(
        f"Webots is not in {' or '.join(map(str, places))}: say where with --webots or WEBOTS_HOME"
    )


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class WebotsSensors:
    """Starts Webots, asks it for frames and stops it."""

    def __init__(
        self,
        place: Place,
        others: list[str],
        home: Path | None = None,
        width: int = 1280,
        height: int = 720,
    ):
        self.skipped = 0
        self._others = others
        self._busy = True  # until it says that it is ready
        home, program = find_webots(home)
        port = _free_port()  # so that two runs, or another Webots, do not get in the way
        self._folder = tempfile.TemporaryDirectory(prefix="vehicle-sim-webots-")
        folder = Path(self._folder.name)
        world = webots_world.write(place, others, width, height, folder)
        self._log = (folder / "webots.log").open("w+")
        self._webots = subprocess.Popen(
            [str(program), "--batch", "--mode=fast", "--minimize", "--no-rendering",
             "--stdout", "--stderr", f"--port={port}", str(world)],
            stdout=self._log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        )  # fmt: skip
        # "spawn": the controller library of Webots must not share the state of this process.
        context = multiprocessing.get_context("spawn")
        self._pipe, other_end = context.Pipe()
        self._reader = context.Process(
            target=_look_around,
            args=(other_end, home, port, len(others), len(place.traffic_lights)),
            daemon=True,
        )
        self._reader.start()
        other_end.close()

    def wait(self, seconds: float = 120.0) -> None:
        """Wait until Webots has loaded the world."""
        if not self._pipe.poll(seconds):
            raise RuntimeError(f"Webots is not ready after {seconds:g} s: {self._last_words()}")
        self._receive()

    def ask(
        self, time_s: float, poses: dict[str, Pose], car: str, lamps: list[str | None] = ()
    ) -> bool:
        """Ask for the frame of this moment. Not done, and counted, if the last is not ready.

        ``car`` may be any of them: it changes places with the one that Webots has the sensors on.
        ``lamps`` says which lamp is on in each traffic light of the place.
        """
        if self._busy:
            self.skipped += 1
            return False
        first = (poses.keys() - set(self._others)).pop()
        others = [poses[first if name == car else name] for name in self._others]
        self._pipe.send((time_s, poses[car], others, lamps))
        self._busy = True
        return True

    def frame(self) -> Frame | None:
        """The frame asked for, once it is ready."""
        if self._pipe.poll():
            return self._receive()
        if self._webots.poll() is not None:
            raise RuntimeError(f"Webots has stopped: {self._last_words()}")
        return None

    def _receive(self) -> Frame | None:
        try:
            answer = self._pipe.recv()
        except EOFError:
            raise RuntimeError(f"the link to Webots broke: {self._last_words()}") from None
        self._busy = False
        return answer

    def _last_words(self) -> str:
        self._log.flush()
        self._log.seek(0)
        return self._log.read()[-1500:].strip() or "it said nothing"

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self._pipe.send(None)
        self._reader.join(5.0)
        if self._reader.is_alive():
            self._reader.terminate()
        self._webots.terminate()
        try:
            self._webots.wait(10.0)
        except subprocess.TimeoutExpired:
            self._webots.kill()
        self._log.close()
        self._folder.cleanup()


def _look_around(pipe, home: Path, port: int, others: int, lights: int) -> None:
    """Runs in its own process: puts the cars in their places and reads the sensors."""
    from PIL import Image

    os.environ["WEBOTS_HOME"] = str(home)
    os.environ["WEBOTS_CONTROLLER_URL"] = f"ipc://{port}/{CAR_NAME}"
    mac = home / "Contents/lib/controller/python"
    sys.path.insert(0, str(mac if mac.is_dir() else home / "lib/controller/python"))
    from controller import Supervisor  # comes with Webots, not from PyPI

    robot = Supervisor()
    step = webots_world.STEP_MS
    camera, lidar = robot.getDevice("camera"), robot.getDevice("lidar")
    camera.enable(step)
    lidar.enable(step)
    lidar.enablePointCloud()
    nodes = [robot.getSelf()] + [robot.getFromDef(f"OTHER{n}") for n in range(others)]
    fields = [(node.getField("translation"), node.getField("rotation")) for node in nodes]
    emission = [
        {
            name: robot.getFromDef(f"LAMP{n}_{name}").getField("emissiveColor")
            for name in webots_world.LAMP_COLORS
        }
        for n in range(lights)
    ]
    on: list[str | None] = [None] * lights
    robot.step(step)
    pipe.send(None)
    while (order := pipe.recv()) is not None:
        time_s, car, rest, lamps = order
        for number, lamp in enumerate(lamps):
            if lamp != on[number]:
                for name, field in emission[number].items():
                    color = webots_world.LAMP_COLORS[name] if name == lamp else (0.0, 0.0, 0.0)
                    field.setSFColor(list(color))
                on[number] = lamp
        for (translation, rotation), pose in zip(fields, [car, *rest], strict=True):
            translation.setSFVec3f([pose.x, pose.y, 0.0])
            rotation.setSFRotation([0.0, 0.0, 1.0, pose.yaw])
        if robot.step(step) == -1:
            break
        size = (camera.getWidth(), camera.getHeight())
        picture = Image.frombuffer("RGBA", size, camera.getImage(), "raw", "BGRA", 0, 1)
        jpeg = io.BytesIO()
        picture.convert("RGB").save(jpeg, "JPEG", quality=JPEG_QUALITY)
        # x, y, z, layer and time of each point; what is out of range is infinite.
        cloud = np.frombuffer(lidar.getPointCloud(data_type="buffer"), np.float32).reshape(-1, 5)
        cloud = cloud[np.isfinite(cloud[:, :3]).all(axis=1), :3]
        pipe.send(Frame(time_s, car, jpeg.getvalue(), cloud.tobytes()))
