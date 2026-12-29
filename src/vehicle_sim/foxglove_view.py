"""The fleet in Foxglove: a map, the place in three dimensions and the signals of each vehicle.

Topics:
  /fleet/gps             the GPS fix of every vehicle, for the Map panel, 10 Hz
  /<vehicle>/signals     speed, pedals, steering wheel, yaw rate and turn signals, 10 Hz
  /<vehicle>/imu         accelerometer and gyroscope, 10 Hz
On a real place also:
  /tf                    where every vehicle is, for the 3D panel, 20 Hz
  /scene                 streets and buildings
  /scene/cars            the body of every vehicle
  /scene/lights          the lamps that are on in the traffic lights
  /scene/trip            the way of the first vehicle to its destination
  and those of dashboard.py
With Webots also, 10 Hz:
  /<vehicle>/camera, /<vehicle>/chase, /<vehicle>/calibration, /<vehicle>/lidar
"""

import colorsys
import math
import struct
import threading
from dataclasses import asdict
from pathlib import Path

import foxglove
from foxglove.channels import (
    CameraCalibrationChannel,
    CompressedImageChannel,
    FrameTransformsChannel,
    LocationFixesChannel,
    PointCloudChannel,
    SceneUpdateChannel,
)
from foxglove.messages import (
    CameraCalibration,
    Color,
    CompressedImage,
    FrameTransform,
    FrameTransforms,
    LinePrimitive,
    LinePrimitiveLineType,
    LocationFix,
    LocationFixes,
    ModelPrimitive,
    PackedElementField,
    PackedElementFieldNumericType,
    Point3,
    PointCloud,
    Pose,
    Quaternion,
    SceneEntity,
    SceneUpdate,
    SpherePrimitive,
    TextPrimitive,
    Timestamp,
    Vector3,
)

from vehicle_sim import webots_world
from vehicle_sim.dashboard import GROUND, CarAt, Dashboard, Health
from vehicle_sim.fleet import Batch
from vehicle_sim.geo import LocalOrigin
from vehicle_sim.model3d import read_glb, write_glb
from vehicle_sim.place import LAMP_AHEAD_M, LAMP_HEIGHTS, Place, parts
from vehicle_sim.sumo import Trip
from vehicle_sim.webots_sensors import Frame, pose_of
from vehicle_sim.webots_sensors import Pose as CarPose


def _color(speed_kmh: float) -> Color:
    """Red when stopped, green at 50 km/h."""
    red, green, blue = colorsys.hsv_to_rgb(min(speed_kmh / 50.0, 1.0) / 3.0, 0.9, 0.9)
    return Color(r=red, g=green, b=blue, a=1.0)


def _rgb(red: float, green: float, blue: float, alpha: float = 1.0) -> Color:
    return Color(r=red, g=green, b=blue, a=alpha)


def _pose(x: float, y: float, z: float) -> Pose:
    return Pose(position=Vector3(x=x, y=y, z=z), orientation=Quaternion(x=0, y=0, z=0, w=1))


def _turned(yaw: float) -> Quaternion:
    return Quaternion(x=0, y=0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))


def _model(content: bytes) -> ModelPrimitive:
    # glTF has y up. Foxglove turns it upright by itself: turning it here too lays it on its side.
    return ModelPrimitive(
        pose=_pose(0, 0, 0),
        scale=Vector3(x=1, y=1, z=1),
        media_type="model/gltf-binary",
        data=content,
    )


class _Newcomers(foxglove.websocket.ServerListener):
    """Remembers the topics that someone has just opened: they still lack what never changes."""

    def __init__(self):
        self._lock = threading.Lock()  # the server calls from its own thread
        self._topics: set[str] = set()

    def on_subscribe(self, client, channel) -> None:
        with self._lock:
            self._topics.add(channel.topic)

    def take(self) -> set[str]:
        with self._lock:
            topics, self._topics = self._topics, set()
        return topics


class FoxgloveView:
    def __init__(self, host: str, port: int, recording: Path | None = None):
        self._context = foxglove.Context()
        self._newcomers = _Newcomers()
        self.server = foxglove.start_server(
            name="vehicle-sim",
            host=host,
            port=port,
            context=self._context,
            server_listener=self._newcomers,
        )
        self._recording = None
        if recording:
            recording.parent.mkdir(parents=True, exist_ok=True)
            self._recording = foxglove.open_mcap(
                recording, allow_overwrite=True, context=self._context
            )
        self.start_us = 0  # Unix time of the first sample
        self._map = LocationFixesChannel("/fleet/gps", context=self._context)
        self._channels: dict[str, foxglove.Channel] = {}
        self._place: Place | None = None

    def _nanos(self, time_s: float) -> int:
        return (self.start_us + round(time_s * 1_000_000)) * 1000

    def _log(self, topic: str, message: dict, nanos: int) -> None:
        if topic not in self._channels:
            self._channels[topic] = foxglove.Channel(
                topic, message_encoding="json", context=self._context
            )
        self._channels[topic].log(message, log_time=nanos)

    def show(self, batches: dict[str, Batch]) -> None:
        """GPS, signals and IMU."""
        fixes, latest = [], 0
        for name, batch in batches.items():
            if not batch.gps:  # the GPS runs at 10 Hz: it sets the pace of the view
                continue
            fix, signals, imu = batch.gps[-1], batch.signals[-1], batch.imu[-1]
            nanos = self._nanos(fix.time_s)
            latest = max(latest, nanos)
            variance = fix.accuracy_m**2
            fixes.append(
                LocationFix(
                    timestamp=_stamp(nanos),
                    frame_id=name,
                    latitude=fix.latitude,
                    longitude=fix.longitude,
                    altitude=fix.altitude_m,
                    position_covariance=[variance, 0, 0, 0, variance, 0, 0, 0, 4 * variance],
                    heading=math.radians(fix.course_deg),
                    color=_color(fix.speed_kmh),
                )
            )
            self._log(f"/{name}/signals", asdict(signals), nanos)
            self._log(f"/{name}/imu", asdict(imu), nanos)
        if fixes:
            self._map.log(LocationFixes(fixes=fixes), log_time=latest)

    # The place in three dimensions

    def open_place(
        self, place: Place, origin: LocalOrigin, names: list[str], trips: list[Trip]
    ) -> None:
        """``trips`` are those of the first vehicle."""
        self._place, self._origin, self._names, self._trips = place, origin, names, trips
        self._transforms = FrameTransformsChannel("/tf", context=self._context)
        self._scenes = {
            topic: SceneUpdateChannel(topic, context=self._context)
            for topic in ("/scene", "/scene/cars", "/scene/lights", "/scene/trip")
        }
        self._still = {"/scene": [_still_scene(place)], "/scene/cars": _cars(names)}
        self._due = set(self._scenes)
        self._lamps: list[str | None] = []
        self._trip = -1
        self._dashboard = Dashboard(self._context, place, names[0], [t.street for t in trips])

    def show_place(
        self, batches: dict[str, Batch], lights: dict[str, str], trip: int, health: Health
    ) -> None:
        """Where the vehicles are now, the traffic lights and the way of the first vehicle."""
        moving = {name: batch.signals[-1] for name, batch in batches.items() if batch.signals}
        if not moving:
            return
        nanos = self._nanos(next(iter(moving.values())).time_s)
        frames, cars = [], {}
        for name, signals in moving.items():
            x, y = self._origin.to_local(signals.latitude, signals.longitude)
            pose = pose_of(x, y, signals.heading_deg)
            frames.append(_frame(nanos, GROUND, name, (pose.x, pose.y, 0.0), _turned(pose.yaw)))
            cars[name] = CarAt(pose.x, pose.y, pose.yaw, signals.speed_kmh)
        self._transforms.log(FrameTransforms(transforms=frames), log_time=nanos)

        self._due |= self._newcomers.take()
        for topic, entities in self._still.items():
            if topic in self._due:
                for entity in entities:
                    self._scenes[topic].log(SceneUpdate(entities=[entity]), log_time=nanos)
        lamps = self._place.lamps(lights)
        if lamps != self._lamps or "/scene/lights" in self._due:
            self._lamps = lamps
            self._scenes["/scene/lights"].log(
                SceneUpdate(entities=[_glow(self._place, lamps)]), log_time=nanos
            )
        if (trip != self._trip or "/scene/trip" in self._due) and trip < len(self._trips):
            self._trip = trip
            self._scenes["/scene/trip"].log(
                SceneUpdate(entities=[_way(self._trips[trip])]), log_time=nanos
            )
        self._due.clear()
        samples = batches[self._names[0]].signals
        self._dashboard.show(nanos, samples, cars, lamps, trip, health)

    # Camera and LiDAR

    def open_sensors(self, name: str, width: int, height: int) -> None:
        self._sensor_car = name
        self._pictures = {
            "camera": CompressedImageChannel(f"/{name}/camera", context=self._context)
        }
        self._calibration = CameraCalibrationChannel(f"/{name}/calibration", context=self._context)
        self._lidar = None
        focal = width / 2 / math.tan(webots_world.CAMERA_ANGLE / 2)
        self._lens = {
            "width": width,
            "height": height,
            "K": [focal, 0, width / 2, 0, focal, height / 2, 0, 0, 1],
            "P": [focal, 0, width / 2, 0, 0, focal, height / 2, 0, 0, 0, 1, 0],
        }

    def show_picture(self, time_s: float, jpeg: bytes, view: str = "camera") -> None:
        """From the camera of the car, or from the one that follows it, "chase"."""
        name, nanos = self._sensor_car, self._nanos(time_s)
        stamp, frame = _stamp(nanos), f"{name}/{view}"
        if view not in self._pictures:
            self._pictures[view] = CompressedImageChannel(f"/{frame}", context=self._context)
        self._pictures[view].log(
            CompressedImage(timestamp=stamp, frame_id=frame, data=jpeg, format="jpeg"),
            log_time=nanos,
        )
        if view != "camera":
            return
        # The camera frame of ROS and OpenCV: x right, y down, z into the picture.
        place = _frame(nanos, name, frame, webots_world.CAMERA_AT,
                       Quaternion(x=-0.5, y=0.5, z=-0.5, w=0.5))  # fmt: skip
        self._transforms.log(FrameTransforms(transforms=[place]), log_time=nanos)
        self._calibration.log(
            CameraCalibration(timestamp=stamp, frame_id=frame, **self._lens), log_time=nanos
        )

    def show_lidar(self, frame: Frame) -> None:
        name, nanos = self._sensor_car, self._nanos(frame.time_s)
        stamp, lidar = _stamp(nanos), f"{name}/lidar"
        if self._lidar is None:
            self._lidar = PointCloudChannel(f"/{lidar}", context=self._context)
        place = _frame(nanos, name, lidar, webots_world.LIDAR_AT, _turned(0.0))
        self._transforms.log(FrameTransforms(transforms=[place]), log_time=nanos)
        self._lidar.log(
            PointCloud(
                timestamp=stamp,
                frame_id=lidar,
                pose=_pose(0, 0, 0),
                point_stride=struct.calcsize("fff"),
                fields=[
                    PackedElementField(
                        name=axis, offset=4 * n, type=PackedElementFieldNumericType.Float32
                    )
                    for n, axis in enumerate("xyz")
                ],
                data=frame.points,
            ),
            log_time=nanos,
        )

    def close(self) -> None:
        self.server.stop()
        if self._recording:
            self._recording.close()


def car_pose(origin: LocalOrigin, batch: Batch) -> CarPose:
    """Where a vehicle is at the end of a batch."""
    signals = batch.signals[-1]
    return pose_of(*origin.to_local(signals.latitude, signals.longitude), signals.heading_deg)


def _stamp(nanos: int) -> Timestamp:
    return Timestamp(nanos // 1_000_000_000, nanos % 1_000_000_000)


def _frame(
    nanos: int, parent: str, child: str, at: tuple[float, float, float], turned: Quaternion
) -> FrameTransform:
    return FrameTransform(
        timestamp=_stamp(nanos),
        parent_frame_id=parent,
        child_frame_id=child,
        translation=Vector3(x=at[0], y=at[1], z=at[2]),
        rotation=turned,
    )


def _still_scene(place: Place) -> SceneEntity:
    return SceneEntity(frame_id=GROUND, id="place", models=[_model(write_glb(parts(place)))])


def _glow(place: Place, lamps: list[str | None]) -> SceneEntity:
    size = Vector3(x=0.26, y=0.26, z=0.26)
    return SceneEntity(
        frame_id=GROUND,
        id="lights",
        spheres=[
            SpherePrimitive(
                pose=_pose(
                    light.x + math.cos(light.yaw) * LAMP_AHEAD_M,
                    light.y + math.sin(light.yaw) * LAMP_AHEAD_M,
                    LAMP_HEIGHTS[lamp],
                ),
                size=size,
                color=_rgb(*webots_world.LAMP_COLORS[lamp]),
            )
            for light, lamp in zip(place.traffic_lights, lamps, strict=True)
            if lamp
        ],
    )


def _cars(names: list[str]) -> list[SceneEntity]:
    """A body for each vehicle, tied to its frame: only the frame moves."""
    body, painted = read_glb(webots_world.CAR_MODEL), {}

    def model(color: tuple | None) -> ModelPrimitive:
        if color not in painted:
            for part in body:
                if part.material.name == "paint" and color:
                    part.material.color = color
            painted[color] = _model(write_glb(body))
        return painted[color]

    colors = [None]  # the first car keeps the colour of the model
    colors += [webots_world.OTHER_COLORS[n % 4] for n in range(len(names) - 1)]
    return [
        SceneEntity(frame_id=name, id=name, frame_locked=True, models=[model(color)])
        for name, color in zip(names, colors, strict=True)
    ]


def _way(trip: Trip) -> SceneEntity:
    end_x, end_y = trip.path[-1]
    line = LinePrimitive(
        type=LinePrimitiveLineType.LineStrip,
        pose=_pose(0, 0, 0.15),
        thickness=0.8,
        points=[Point3(x=x, y=y, z=0.0) for x, y in trip.path],
        color=_rgb(0.2, 0.6, 1.0, 0.8),
    )
    label = TextPrimitive(
        pose=_pose(end_x, end_y, 12.0),
        billboard=True,
        font_size=4.0,
        color=_rgb(0.2, 0.6, 1.0),
        text=trip.street,
    )
    return SceneEntity(frame_id=GROUND, id="trip", lines=[line], texts=[label])
