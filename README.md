# vehicular-data-simulation

Simulates road traffic and gives the signals of each vehicle, named after the
[COVESA Vehicle Signal Specification](https://covesa.github.io/vehicle_signal_specification/).

The goal is up to 100 vehicles streaming in real time, with camera and LiDAR on a few of them.
What works today: SUMO drives the traffic, 100 vehicles stream their signals, GPS and IMU live, and
Foxglove shows them on a map. The drive of one vehicle can also be written as CSV files that a
replayer of recorded sessions can play back.

## Quick start

You need [uv](https://github.com/astral-sh/uv). SUMO is installed with the other dependencies
(on a Mac: Apple silicon and macOS 15 or later).

### Live

```bash
uv run vehicle-sim-live
```

It starts 100 vehicles for 15 minutes and prints how well it kept up at the end. It is ready once
the traffic has got going, a few seconds after the start.

To see it, open [Foxglove](https://foxglove.dev/download), choose *Open connection*, *Foxglove
WebSocket* and `ws://localhost:8765`, and add a Map panel with the topic `/fleet/gps`. A vehicle is
red when stopped and green at 50 km/h. `/car-1/signals` and `/car-1/imu` can go in a Plot panel.

| Option | Default | Meaning |
|---|---|---|
| `--vehicles` | 100 | Vehicles on the road, up to 100. |
| `--minutes` | 15 | Length of the run. |
| `--seed` | 1 | The same seed gives the same drive. |
| `--port` | 7800 | Port of the stream. |
| `--foxglove-port` | 8765 | Port for Foxglove; `--no-foxglove` turns it off. |
| `--record FILE.mcap` | | Also saves what Foxglove shows. |
| `--host` | 127.0.0.1 | Address to listen on. There is no password, so think before opening it to a network. |

### One vehicle to files

```bash
uv run vehicle-sim out/drive/general/csv --minutes 3
```

| Option | Default | Meaning |
|---|---|---|
| `--minutes` | 1 | Length of the drive. |
| `--vehicles` | 1 | Vehicles on the road, up to 100. The first one is written. |
| `--seed` | 1 | The same seed gives the same drive. |
| `--start-unix` | 1488219600 | Time of the first sample. The default is the start of the segment that the replay side looks for. |

## How it works

```text
SUMO, 20 steps a second  ->  VehicleState  ->  VehicleModel, 100 Hz  ->  CSV files
        sumo.py                 state.py         vehicle_model.py       csv_session.py
                                                       |
                                                       +->  GPS and IMU  ->  TCP stream, Foxglove
                                                            sensors.py       stream.py, foxglove_view.py
```

`VehicleState` (position, heading, speed, acceleration, turn signals) is the only thing the model
knows about a simulator. Another one, such as Webots or CARLA, only has to fill it in.

SUMO knows nothing of pedals or steering wheels, so the model works them out:

- **Accelerator and brake** from the acceleration, air drag, rolling resistance and engine power.
- **Steering wheel** from the yaw rate and the speed, with a bicycle model with understeer.
- **Yaw rate** from the heading, smoothed, because SUMO gives it in steps.

- **IMU** (100 Hz) from the same motion, plus noise and a slow bias. Axes as in ISO 8855: forwards,
  left, up. Turning left is therefore positive, unlike in the other signals.
- **GPS** (10 Hz) from the true position, plus noise and an error of a metre or two that wanders.

## The stream

Connect to the TCP port, send the name of a vehicle and a line break, and read one JSON object per
line:

```text
$ echo car-1 | nc localhost 7800
{"sensor":"speed","time_us":1798483200010000,"speed_kmh":42.170000}
```

| `sensor` | Values | Rate |
|---|---|---|
| `speed` | `speed_kmh` | 100 Hz |
| `accelerator` | `accelerator_percent` | 100 Hz |
| `brake` | `brake_kpa` | 50 Hz |
| `steering` | `steering_deg`, `steering_speed_dps` | 100 Hz |
| `yaw_rate` | `yaw_rate_dps` | 100 Hz |
| `position` | `latitude`, `longitude`, `heading_deg`: the true ones | 100 Hz |
| `turn_signals` | `left`, `right`, 0 or 1 | 25 Hz |
| `imu` | `accel_x_mps2` to `gyro_z_dps` | 100 Hz |
| `gps` | `latitude`, `longitude`, `altitude_m`, `course_deg`, `speed_kmh`, `accuracy_m` | 10 Hz |

The last line is `{"end":true,"lines":N}`, with the number of lines before it. A client gets what
happens from the moment it connects. One that falls about 4 MB behind is disconnected.

## The files

Eight CSV files with the names, columns and rates of a session of the Honda Research Institute
Driving Dataset (HDD).

| File | Signals | Rate |
|---|---|---|
| `vel.csv` | Speed, km/h | 100 Hz |
| `accel_pedal.csv` | Accelerator, % | 100 Hz |
| `brake_pedal.csv` | Brake pressure, kPa | 50 Hz |
| `steer.csv` | Steering wheel angle and speed, degrees and degrees/s | 100 Hz |
| `yaw.csv` | Yaw rate, degrees/s | 100 Hz |
| `rtk_pos.csv` | Latitude (in the column `lng`) and longitude (in `lat`), as in the dataset | 100 Hz |
| `turn_signal.csv` | Left and right turn signal, 0 or 1 | 25 Hz |
| `rtk_track.csv` | Course over ground (in `GPS_Roll`), 360 minus it (in `GPS_Pitch`), and two zeros | 100 Hz |

Turning left is negative for the steering wheel and the yaw rate, as in the dataset. VSS uses the
opposite sign.

## Limits

- The values are plausible, not measured: the car is a generic mid-size one.
- The road network is a made-up, flat grid of streets laid over Madrid.
- The errors of GPS and IMU are typical of automotive parts, not those of a given product. There
  are no tunnels or lost satellites, and the car body does not lean.
- There is no camera or LiDAR yet. The CSV files have neither GPS errors nor IMU.

## Tests

```bash
uv run pytest
uv run ruff check
```
