"""Shows the traffic in Unreal Engine and gets its pictures back.

Unreal connects to a TCP port of this computer. All the lengths are in centimetres and the angles
in degrees, in the axes of Unreal: x east, y south, turning clockwise.

1. On connecting, Unreal gets one line of JSON that says what to prepare: the cars with their
   colours (null: the colour of the model), the size of the pictures, where the camera is on the
   car and its angle of view.
2. For each moment it gets one line: ``{"time_s": ..., "focus": 0, "cars": [[x, y, yaw], ...],
   "lamps": [...]}``. ``focus`` is the place in the list of the car to look from; it may change
   from one moment to the next. The lamps are "red", "yellow", "green" or null for each traffic
   light of spots.json, in its order.
3. It answers with one line, ``{"time_s": ..., "pictures": {"camera": 81234, "chase": 90211}}``,
   and then the bytes of these files, JPEG or PNG, in that order.

The next moment only goes out after the answer: while Unreal is busy, moments are skipped and
counted, and the traffic goes on. Unreal may come and go at any time.
"""

import contextlib
import io
import json
import math
import socket
import threading
import time
from dataclasses import dataclass

from PIL import Image

from vehicle_sim import webots_world
from vehicle_sim.webots_sensors import JPEG_QUALITY, Pose

PICTURES = ("camera", "chase")
MOST_BYTES = 50_000_000  # of one picture
SILENCE_S = 30.0  # a question without an answer for this long: Unreal has hung


@dataclass(frozen=True, slots=True)
class Pictures:
    time_s: float
    jpegs: dict[str, bytes]


def spot(pose: Pose) -> list[float]:
    return [round(pose.x * 100, 1), round(-pose.y * 100, 1), round(-math.degrees(pose.yaw), 2)]


class UnrealLink:
    def __init__(self, vehicles: int, port: int, width: int = 1280, height: int = 720):
        self.skipped = 0
        colors = webots_world.OTHER_COLORS
        x, y, z = webots_world.CAMERA_AT
        self._welcome = {
            "colors": [None, *(colors[n % len(colors)] for n in range(vehicles - 1))],
            "width": width,
            "height": height,
            "camera_at": [x * 100, -y * 100, z * 100],
            "camera_angle": round(math.degrees(webots_world.CAMERA_ANGLE), 3),
        }
        self._lock = threading.Lock()
        self._client: socket.socket | None = None
        self._busy, self._closed = False, False
        self._asked = 0.0
        self._latest: Pictures | None = None
        self._server = socket.create_server(("127.0.0.1", port))
        self.port = self._server.getsockname()[1]
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    @property
    def connected(self) -> bool:
        return self._client is not None

    def ask(
        self, time_s: float, poses: list[Pose], lamps: list[str | None], focus: int = 0
    ) -> bool:
        """Ask for the pictures of this moment, seen from the car number ``focus``."""
        with self._lock:
            if self._client is None:
                return False
            if self._busy:
                self.skipped += 1
                if time.monotonic() - self._asked > SILENCE_S:
                    self._hang_up(self._client)
                return False
            order = {
                "time_s": time_s,
                "focus": focus,
                "cars": [spot(pose) for pose in poses],
                "lamps": lamps,
            }
            self._busy, self._asked = True, time.monotonic()
            with contextlib.suppress(OSError):  # the other thread notices too, and tidies up
                self._client.sendall(_line(order))
            return True

    def pictures(self) -> Pictures | None:
        """The newest pictures, once."""
        with self._lock:
            latest, self._latest = self._latest, None
            return latest

    def close(self) -> None:
        self._closed = True
        with self._lock:
            for each in (self._client, self._server):
                if each:
                    self._hang_up(each)
        self._server.close()
        self._thread.join(5.0)

    @staticmethod
    def _hang_up(connection: socket.socket) -> None:
        with contextlib.suppress(OSError):  # whoever waits for it wakes up
            connection.shutdown(socket.SHUT_RDWR)

    def _serve(self) -> None:
        while not self._closed:
            try:
                client, _ = self._server.accept()
            except OSError:
                return
            with client, client.makefile("rb") as answers:
                try:
                    client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    client.sendall(_line(self._welcome))
                    with self._lock:
                        self._client, self._busy = client, False
                    while not self._closed:
                        self._receive(answers)
                except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                    if not self._closed:
                        print(f"Unreal has gone: {error or type(error).__name__}")
                finally:
                    with self._lock:
                        self._client = None

    def _receive(self, answers) -> None:
        line = answers.readline(100_000)
        if not line:
            raise ConnectionError("it closed the connection")
        head = json.loads(line)
        jpegs = {}
        for name, size in head["pictures"].items():
            if name not in PICTURES or not 0 < size <= MOST_BYTES:
                raise ValueError(f"unexpected picture {name!r} of {size} bytes")
            content = answers.read(size)
            if len(content) < size:
                raise ConnectionError("it closed the connection")
            jpegs[name] = _jpeg(content)
        with self._lock:
            self._latest, self._busy = Pictures(float(head["time_s"]), jpegs), False


def _line(content: dict) -> bytes:
    return json.dumps(content, separators=(",", ":")).encode() + b"\n"


def _jpeg(content: bytes) -> bytes:
    if content.startswith(b"\xff\xd8"):
        return content
    made = io.BytesIO()
    Image.open(io.BytesIO(content)).convert("RGB").save(made, "JPEG", quality=JPEG_QUALITY)
    return made.getvalue()
