"""Writes the drive of one vehicle as a recorded session: eight CSV files, one per sensor.

The files have the names, the columns and the rates of the ``general/csv`` folder of a session of
the Honda Research Institute Driving Dataset (HDD), so whatever replays such a session can replay
a simulated one. Two oddities of the dataset are kept on purpose:

- in ``rtk_pos.csv`` the column ``lng`` holds the latitude and ``lat`` the longitude;
- in ``rtk_track.csv`` the column ``GPS_Roll`` holds the course over ground, clockwise from
  north, and ``GPS_Pitch`` is 360 minus that. The other two columns are small angles of the car
  body, always zero here because the simulated roads are flat.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

from vehicle_sim.vehicle_model import RATE_HZ, Signals


@dataclass(frozen=True, slots=True)
class File:
    name: str
    rate_hz: int
    columns: dict[str, Callable[[Signals], str]]


FILES = (
    File("vel.csv", 100, {"speed": lambda s: f"{s.speed_kmh:.6f}"}),
    File("accel_pedal.csv", 100, {"pedalangle(percent)": lambda s: f"{s.accelerator_percent:.6f}"}),
    File("brake_pedal.csv", 50, {"pedalpressure(kPa)": lambda s: f"{s.brake_kpa:.6f}"}),
    File("steer.csv", 100, {"steer_angle": lambda s: f"{s.steering_deg:.6f}",
                            "steer_speed": lambda s: f"{s.steering_speed_dps:.6f}"}),
    File("yaw.csv", 100, {"yaw(degree/s)": lambda s: f"{s.yaw_rate_dps:.6f}"}),
    File("rtk_pos.csv", 100, {"lng": lambda s: f"{s.latitude:.9f}",
                              "lat": lambda s: f"{s.longitude:.9f}"}),
    File("turn_signal.csv", 25, {"lturn": lambda s: str(int(s.turn_left)),
                                 "rturn": lambda s: str(int(s.turn_right))}),
    File("rtk_track.csv", 100, {"GPS_course": lambda s: "0.000000",
                                "GPS_Yaw(heading)": lambda s: "0.000000",
                                "GPS_Pitch": lambda s: f"{(360.0 - s.heading_deg) % 360.0:.6f}",
                                "GPS_Roll": lambda s: f"{s.heading_deg:.6f}"}),
)  # fmt: skip


class SessionWriter:
    """Writes the samples of one vehicle, in order, into ``folder``."""

    def __init__(self, folder: Path, start_unix: int):
        """``start_unix`` is the time of the first sample, in whole Unix seconds."""
        self.start_unix = start_unix
        self.rows = 0
        self._sample = 0
        folder.mkdir(parents=True, exist_ok=True)
        self._open: list[tuple[File, TextIO]] = []
        for file in FILES:
            target = (folder / file.name).open("w", encoding="utf-8", newline="")
            target.write(",".join(["unix_timestamp", "iso_timestamp", *file.columns]) + "\n")
            self._open.append((file, target))

    def write(self, signals: Signals) -> None:
        micros = round(signals.time_s * 1_000_000)
        seconds, micros = divmod(micros, 1_000_000)
        unix = self.start_unix + seconds
        iso = datetime.fromtimestamp(unix, UTC).strftime("%Y-%m-%dT%H:%M:%S")
        stamp = f"{unix}.{micros:06d}000,{iso}.{micros:06d}Z"
        for file, target in self._open:
            if self._sample % (RATE_HZ // file.rate_hz) == 0:
                values = ",".join(column(signals) for column in file.columns.values())
                target.write(f"{stamp},{values}\n")
                self.rows += 1
        self._sample += 1

    def __enter__(self) -> "SessionWriter":
        return self

    def __exit__(self, *_) -> None:
        for _, target in self._open:
            target.close()
