"""What the selected car tells a dashboard in Foxglove, besides its signals.

Topics:
  /diagnostics        how each sensor and the simulator itself are doing, 1 Hz
  /events             what happens on the way, as log messages
  /selected/state     in words: moving or stopped, the light ahead, the destination, 10 Hz
  /selected/boxes     boxes around the cars and traffic lights nearby, 10 Hz
  /selected/audio     the sound of the motor, the tyres and the indicators, 20 Hz

The boxes are where the simulator knows that things are. Nothing detects them in the camera or the
LiDAR. The sound is made up from the speed and the pedals.
"""

import json
import math
from dataclasses import dataclass

import foxglove
import numpy as np
from foxglove.channels import LogChannel, RawAudioChannel, SceneUpdateChannel
from foxglove.messages import (
    Color,
    CubePrimitive,
    LinePrimitive,
    LinePrimitiveLineType,
    Log,
    LogLevel,
    Point3,
    Pose,
    Quaternion,
    RawAudio,
    SceneEntity,
    SceneUpdate,
    TextPrimitive,
    Timestamp,
    Vector3,
)

from vehicle_sim.place import Place
from vehicle_sim.vehicle_model import Signals

GROUND = "map"
BOX_RANGE_M = 60.0
CAR_BOX = (4.7, 2.1, 1.5)
OK, WARNING, ERROR = 0, 1, 2
AUDIO_HZ = 16_000
STOPPED_KMH, PARKED_AFTER_S = 0.5, 12.0
_DIAGNOSTICS_SCHEMA = {
    "type": "object",
    "properties": {
        "header": {
            "type": "object",
            "properties": {
                "stamp": {
                    "type": "object",
                    "properties": {"sec": {"type": "integer"}, "nsec": {"type": "integer"}},
                },
                "frame_id": {"type": "string"},
            },
        },
        "status": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "level": {"type": "integer"},
                    "name": {"type": "string"},
                    "message": {"type": "string"},
                    "hardware_id": {"type": "string"},
                    "values": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"key": {"type": "string"}, "value": {"type": "string"}},
                        },
                    },
                },
            },
        },
    },
}


@dataclass(frozen=True, slots=True)
class CarAt:
    """A car on the ground, in metres from the origin; ``yaw`` in radians, 0 = east."""

    x: float
    y: float
    yaw: float
    speed_kmh: float


@dataclass(slots=True)
class Health:
    """What the simulator counts. Totals since the start."""

    late_ms: float = 0.0
    clients: int = 0
    sensors: bool = False
    frames: int = 0
    frames_skipped: int = 0
    points: int = 0  # in the last turn of the LiDAR


def _stamp(nanos: int) -> Timestamp:
    return Timestamp(nanos // 1_000_000_000, nanos % 1_000_000_000)


class Dashboard:
    def __init__(self, context: foxglove.Context, place: Place):
        self._place = place
        self._diagnostics = foxglove.Channel(
            "/diagnostics",
            message_encoding="json",
            schema=foxglove.Schema(
                name="diagnostic_msgs/DiagnosticArray",
                encoding="jsonschema",
                data=json.dumps(_DIAGNOSTICS_SCHEMA).encode(),
            ),
            context=context,
        )
        self._state = foxglove.Channel("/selected/state", message_encoding="json", context=context)
        self._events = LogChannel("/events", context=context)
        self._boxes = SceneUpdateChannel("/selected/boxes", context=context)
        self._audio = RawAudioChannel("/selected/audio", context=context)
        self._sound = Sound()
        self._steps = 0
        self._before = Health()

    def select(self, name: str, streets: list[str]) -> None:
        """The car to tell about. ``streets`` are its destinations, one for each trip."""
        self._name, self._streets = name, streets
        self._stopped_since: float | None = None
        self._last: dict[str, object] = {}

    def show(
        self,
        nanos: int,
        samples: list[Signals],
        cars: dict[str, CarAt],
        lamps: list[str | None],
        trip: int,
        health: Health,
    ) -> None:
        """One step of the traffic. ``samples`` are the signals of the car in it."""
        self._audio.log(
            RawAudio(timestamp=_stamp(nanos), data=self._sound.play(samples), format="pcm-s16",
                     sample_rate=AUDIO_HZ, number_of_channels=1),
            log_time=nanos,
        )  # fmt: skip
        now, here = samples[-1], cars[self._name]
        state = self._describe(now, here, lamps, trip)
        self._tell(nanos, state, trip)
        if self._steps % 2 == 0:
            self._state.log(state, log_time=nanos)
            self._boxes.log(
                SceneUpdate(entities=[self._around(nanos, here, cars, lamps)]), log_time=nanos
            )
        if self._steps % 20 == 0:
            self._diagnostics.log(self._check(nanos, health), log_time=nanos)
        self._steps += 1

    # The state and the events

    def _describe(
        self, now: Signals, here: CarAt, lamps: list[str | None], trip: int
    ) -> dict[str, object]:
        if now.speed_kmh >= STOPPED_KMH:
            self._stopped_since, motion = None, "moving"
        else:
            if self._stopped_since is None:
                self._stopped_since = now.time_s
            motion = "stopped"
        ahead = self._light_ahead(here)
        light = (lamps[ahead[0]] or "off") if ahead else "none"
        if motion == "stopped" and not ahead and now.time_s - self._stopped_since > PARKED_AFTER_S:
            motion = "parked"
        turning = "left" if now.turn_left else "right" if now.turn_right else "off"
        return {
            "car": self._name,
            "motion": motion,
            "light_ahead": light,
            "light_distance_m": round(ahead[1], 1) if ahead else None,
            "indicator": turning,
            "destination": self._streets[trip] if trip < len(self._streets) else "",
            "trip": trip + 1,
        }

    def _light_ahead(self, here: CarAt) -> tuple[int, float] | None:
        """The next traffic light that shines at this car: its number and how far it is."""
        best = None
        cos, sin = math.cos(here.yaw), math.sin(here.yaw)
        for number, light in enumerate(self._place.traffic_lights):
            dx, dy = light.x - here.x, light.y - here.y
            ahead, aside = dx * cos + dy * sin, dy * cos - dx * sin
            facing = math.cos(light.yaw - here.yaw) < -0.8
            if 0 < ahead < BOX_RANGE_M and -9 < aside < 0 and facing:
                if best is None or ahead < best[1]:
                    best = (number, ahead)
        return best

    def _tell(self, nanos: int, state: dict[str, object], trip: int) -> None:
        last, said = self._last, []
        if last.get("trip") != state["trip"]:
            said.append(f"Trip {trip + 1}: driving to {state['destination']}")
        if last.get("motion") != state["motion"]:
            waiting = state["motion"] == "stopped" and state["light_ahead"] in ("red", "yellow")
            if waiting:
                said.append(f"Waiting at a {state['light_ahead']} light")
            elif state["motion"] == "parked":
                said.append(f"Parked in {state['destination']}")
            elif state["motion"] == "moving" and last:
                said.append("Moving off")
            elif last:
                said.append("Stopped")
        if state["indicator"] not in ("off", last.get("indicator")):
            said.append(f"Indicating {state['indicator']}")
        for message in said:
            self.tell(nanos, message)
        self._last = state

    def tell(self, nanos: int, message: str) -> None:
        self._events.log(
            Log(timestamp=_stamp(nanos), level=LogLevel.Info, message=message, name=self._name),
            log_time=nanos,
        )

    # The boxes

    def _around(
        self, nanos: int, here: CarAt, cars: dict[str, CarAt], lamps: list[str | None]
    ) -> SceneEntity:
        cubes, texts, edges = [], [], []

        def add(x, y, z, yaw, size, color, label) -> None:
            turned = Quaternion(x=0, y=0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))
            pose = Pose(position=Vector3(x=x, y=y, z=z), orientation=turned)
            red, green, blue = color
            cubes.append(CubePrimitive(pose=pose, size=Vector3(x=size[0], y=size[1], z=size[2]),
                                       color=Color(r=red, g=green, b=blue, a=0.28)))  # fmt: skip
            edges.append(
                LinePrimitive(type=LinePrimitiveLineType.LineList, pose=pose, thickness=0.06,
                              points=_edges(size), color=Color(r=red, g=green, b=blue, a=1.0))
            )  # fmt: skip
            texts.append(
                TextPrimitive(
                    pose=Pose(position=Vector3(x=x, y=y, z=z + size[2] / 2 + 0.6),
                              orientation=Quaternion(x=0, y=0, z=0, w=1)),
                    billboard=True, font_size=0.7, color=Color(r=1, g=1, b=1, a=1), text=label,
                )
            )  # fmt: skip

        for name, car in cars.items():
            away = math.hypot(car.x - here.x, car.y - here.y)
            if name != self._name and away < BOX_RANGE_M:
                add(car.x, car.y, CAR_BOX[2] / 2, car.yaw, CAR_BOX, (1.0, 0.62, 0.1),
                    f"{name}  {car.speed_kmh:.0f} km/h  {away:.0f} m")  # fmt: skip
        colors = {"red": (1.0, 0.2, 0.15), "yellow": (1.0, 0.8, 0.1), "green": (0.2, 0.9, 0.4)}
        for light, lamp in zip(self._place.traffic_lights, lamps, strict=True):
            away = math.hypot(light.x - here.x, light.y - here.y)
            if away < BOX_RANGE_M:
                color, label = colors.get(lamp, (0.6, 0.6, 0.6)), f"{lamp or 'off'}  {away:.0f} m"
                add(light.x, light.y, 2.9, light.yaw, (0.6, 0.6, 1.2), color, label)
        return SceneEntity(timestamp=_stamp(nanos), frame_id=GROUND, id="boxes",
                           cubes=cubes, lines=edges, texts=texts)  # fmt: skip

    # How things are going

    def _check(self, nanos: int, health: Health) -> dict:
        """Compares with a second ago."""
        frames = health.frames - self._before.frames
        skipped = health.frames_skipped - self._before.frames_skipped
        first = self._steps == 0
        self._before = health

        def status(name: str, level: int, message: str, **values) -> dict:
            return {
                "level": level, "name": name, "message": message, "hardware_id": "selected",
                "values": [{"key": key.replace("_", " "), "value": str(value)}
                           for key, value in values.items()],
            }  # fmt: skip

        def rate(what: str) -> tuple[int, str]:
            if not health.sensors:
                return WARNING, "Off: started without --sensors"
            if first or frames >= 8:
                return OK, "Running"
            return (WARNING, f"Slow {what}") if frames >= 2 else (ERROR, f"No {what}")

        late = health.late_ms
        checks = [
            status("Clock", OK if late < 50 else WARNING if late < 500 else ERROR,
                   "On time" if late < 50 else "Behind the clock", delay_ms=round(late, 1)),
            status("GPS", OK, "Running", car=self._name, rate_hz=10),
            status("IMU", OK, "Running", rate_hz=100),
            status("Camera", *rate("pictures"), pictures_last_second=frames,
                   skipped_last_second=skipped, skipped_in_all=health.frames_skipped),
            status("LiDAR", *rate("turns"), turns_last_second=frames, points=health.points),
            status("Data stream", OK, "Ready", clients=health.clients),
        ]  # fmt: skip
        stamp = {"sec": nanos // 1_000_000_000, "nsec": nanos % 1_000_000_000}
        return {"header": {"stamp": stamp, "frame_id": self._name}, "status": checks}


def _edges(size: tuple[float, float, float]) -> list[Point3]:
    x, y, z = (side / 2 for side in size)
    ends = []
    for a in (-1, 1):
        for b in (-1, 1):
            ends += [(-x, a * y, b * z), (x, a * y, b * z), (a * x, -y, b * z), (a * x, y, b * z),
                     (a * x, b * y, -z), (a * x, b * y, z)]  # fmt: skip
    return [Point3(x=px, y=py, z=pz) for px, py, pz in ends]


class Sound:
    """An electric motor, the tyres and the ticking of the indicators, without gaps."""

    def __init__(self):
        self._turn = 0.0  # of the motor, in radians
        self._low = 0.0  # what is left of the tyre noise from the sample before
        self._noise = np.random.default_rng(1)
        self._time = 0  # in samples

    def play(self, samples: list[Signals]) -> bytes:
        """The sound of these samples of the signals, as 16-bit numbers."""
        each = AUDIO_HZ // 100
        count = each * len(samples)
        at = np.arange(count) / each
        steps = np.arange(len(samples))
        speed = np.interp(at, steps, [s.speed_kmh for s in samples])
        effort = np.interp(at, steps, [s.accelerator_percent for s in samples]) / 100
        turns = self._turn + np.cumsum(2 * math.pi * (60 + speed * 9) / AUDIO_HZ)
        self._turn = float(turns[-1] % (2 * math.pi))
        rolling = np.minimum(speed / 50, 1.0)
        motor = np.sin(turns) + 0.5 * np.sin(2 * turns) + 0.25 * np.sin(5 * turns)
        made = motor * (0.05 + 0.16 * effort) * np.minimum(speed / 5, 1.0)
        rough = np.empty(count)
        level = self._low
        for number, grain in enumerate(self._noise.normal(size=count).tolist()):
            level += 0.12 * (grain - level)
            rough[number] = level
        self._low = level
        made += rough * 0.25 * rolling
        if samples[-1].turn_left or samples[-1].turn_right:
            place = (self._time + np.arange(count)) % (AUDIO_HZ * 3 // 8)
            made += np.where(place < 90, np.sin(place * 1.1) * 0.35 * np.exp(-place / 25), 0.0)
        self._time += count
        return (made.clip(-1, 1) * 32_000).astype("<i2").tobytes()
