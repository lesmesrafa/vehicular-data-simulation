"""The fleet in Foxglove: a map with every vehicle and the signals of each one.

Topics, at 10 Hz:
  /fleet/gps           the GPS fix of every vehicle, for the Map panel
  /<vehicle>/signals   speed, pedals, steering wheel, yaw rate and turn signals
  /<vehicle>/imu       accelerometer and gyroscope
"""

import colorsys
import math
from dataclasses import asdict
from pathlib import Path

import foxglove
from foxglove.channels import LocationFixesChannel
from foxglove.messages import Color, LocationFix, LocationFixes, Timestamp

from vehicle_sim.fleet import Batch

RATE_HZ = 10


def _color(speed_kmh: float) -> Color:
    """Red when stopped, green at 50 km/h."""
    red, green, blue = colorsys.hsv_to_rgb(min(speed_kmh / 50.0, 1.0) / 3.0, 0.9, 0.9)
    return Color(r=red, g=green, b=blue, a=1.0)


class FoxgloveView:
    def __init__(self, host: str, port: int, recording: Path | None = None):
        self._context = foxglove.Context()
        self.server = foxglove.start_server(
            name="vehicle-sim", host=host, port=port, context=self._context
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

    def _log(self, topic: str, message: dict, nanos: int) -> None:
        if topic not in self._channels:
            self._channels[topic] = foxglove.Channel(
                topic, message_encoding="json", context=self._context
            )
        self._channels[topic].log(message, log_time=nanos)

    def show(self, batches: dict[str, Batch]) -> None:
        fixes, latest = [], 0
        for name, batch in batches.items():
            if not batch.gps:  # the GPS runs at 10 Hz: it sets the pace of the view
                continue
            fix, signals, imu = batch.gps[-1], batch.signals[-1], batch.imu[-1]
            nanos = (self.start_us + round(fix.time_s * 1_000_000)) * 1000
            latest = max(latest, nanos)
            variance = fix.accuracy_m**2
            fixes.append(
                LocationFix(
                    timestamp=Timestamp(nanos // 1_000_000_000, nanos % 1_000_000_000),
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

    def close(self) -> None:
        self.server.stop()
        if self._recording:
            self._recording.close()
