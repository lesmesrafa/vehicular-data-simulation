# vehicular-data-simulation

Simulates road traffic and gives the signals of each vehicle, named after the
[COVESA Vehicle Signal Specification](https://covesa.github.io/vehicle_signal_specification/).

The goal is up to 100 vehicles streaming in real time, with camera and LiDAR on a few of them.
What works today is the first step: SUMO drives the traffic, and the drive of one vehicle is
written as CSV files that a replayer of recorded sessions can play back.

## Quick start

You need [uv](https://github.com/astral-sh/uv). SUMO is installed with the other dependencies
(on a Mac: Apple silicon and macOS 15 or later).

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
```

`VehicleState` (position, heading, speed, acceleration, turn signals) is the only thing the model
knows about a simulator. Another one, such as Webots or CARLA, only has to fill it in.

SUMO knows nothing of pedals or steering wheels, so the model works them out:

- **Accelerator and brake** from the acceleration, air drag, rolling resistance and engine power.
- **Steering wheel** from the yaw rate and the speed, with a bicycle model with understeer.
- **Yaw rate** from the heading, smoothed, because SUMO gives it in steps.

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
- The position has no GPS error yet, and there is no IMU, camera or LiDAR.
- It writes files; it does not stream yet.

## Tests

```bash
uv run pytest
uv run ruff check
```
