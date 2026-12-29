# vehicular-data-simulation

Simulates road traffic and gives the signals of each vehicle, named after the
[COVESA Vehicle Signal Specification](https://covesa.github.io/vehicle_signal_specification/).

What works today: cars drive on the real streets of Maxvorstadt in Munich, each one from
destination to destination, and stream their signals, GPS and IMU live. The car that you select also has a
camera and a LiDAR. [Foxglove](https://foxglove.dev/download) shows it all in 3D and on a map. The goal
is up to 100 vehicles with camera and LiDAR on a few of them.

## Quick start

You need [uv](https://github.com/astral-sh/uv). SUMO is installed with the other dependencies
(on a Mac: Apple silicon and macOS 15 or later).

### One car with camera and LiDAR

This also needs [Webots R2027a](https://github.com/cyberbotics/webots/releases).

```bash
uv run vehicle-sim-live --sensors --webots ~/path/to/Webots.app
```

In Foxglove, choose *Open connection*, *Foxglove WebSocket* and `ws://localhost:8765`, and then
*Import from file* in the layout menu with [layouts/one-car.json](layouts/one-car.json).
It has five tabs:

- **Drive:** the car from behind, the map, the camera, and what the LiDAR sees.
- **Cars:** a table of all the cars, and the camera, signals and IMU of the selected one.
- **VSS:** every signal of the standard vehicle catalogue, and its actuators; see [below](#every-vss-signal).
- **Dashboard:** gauges, the light ahead, the indicators, and graphs.
- **Diagnostics:** how each sensor is doing, the events on the way, the sound of the car and the raw data.

**To look at another car,** change `selected_car` in the *Parameters* panel, for example to `car-7` or just `7`.
The cameras, the LiDAR and all the other panels then follow that car. Everyone who is connected sees the
same one. The signals and the IMU of every car are always there, as `/car-7/signals` and `/car-7/imu`.

Without `--sensors` it does not need Webots, and there is no camera or LiDAR.

### Every VSS signal

Each car has all the 1,382 sensors, actuators and attributes of the
[COVESA Vehicle Signal Specification](https://github.com/COVESA/vehicle_signal_specification) 6.1, with its
names, units and signs. There are three kinds of values ([vss_car.py](src/vehicle_sim/vss_car.py)):

- **From the drive:** speed, wheels, pedals, steering, motors or engine, gearbox, battery or fuel, position,
  lights, and the distance to the cars around it.
- **Plausible values that hold still or wander a little:** doors, seats, climate, radio, driver, weather.
- **Not available** (`null`): what this car does not have, such as an engine in an electric car. Cars 3, 6, 9
  and so on have a petrol engine; the others are electric. No car has a range extender or a diesel filter.

**To set an actuator,** open the *VSS* tab and change two parameters: `vss_actuator`, for example to
`Vehicle.Cabin.Door.Row1.DriverSide.IsOpen`, and then `vss_value`, for example to `true`. It holds for the
selected car until you write `auto`. *What happened* says if a value was refused. The car's data changes, and
what follows from it (the door's position becomes 100), but not its pictures nor the way it drives, which is up
to the traffic simulator.

The selected car is updated ten times a second as `/selected/vss`, and every car once a second as `/car-7/vss`.
In the stream, `car-7 vss` instead of `car-7` gives one line per signal: first all, then those that change.

### Pictures by Unreal Engine (in progress)

With `--unreal`, Unreal Engine can connect to port 7830, follow the traffic and send back two pictures: from
the camera of the car and from behind it. [unreal_link.py](src/vehicle_sim/unreal_link.py) explains how they
talk. `tools/make_unreal.py` writes the streets, the houses and the car for Unreal, and
[layouts/unreal.json](layouts/unreal.json) shows the result.

The scripts that build and run the scene are in [tools/unreal](tools/unreal), and those that trace the
streets from the aerial photo are in [tools/street](tools/street). They were written for one Mac with Unreal
5.9 and expect its folders under `~/webots-bench`. The Unreal project and the downloaded data are not in this
repository. `tools/make_lod2.py` uses the official 3D buildings of Bavaria, and the streets are traced from
its aerial photos: Bayerische Vermessungsverwaltung – www.geodaten.bayern.de, CC BY 4.0, changed.

### More cars

```bash
uv run vehicle-sim-live --vehicles 100
```

On the map, a vehicle is red when stopped and green at 50 km/h. At the end the program prints how well it
kept up with the clock.

| Option | Default | Meaning |
|---|---|---|
| `--vehicles` | 1 | Vehicles on the road, up to 100. |
| `--sensors` | | Camera and LiDAR on the selected vehicle. |
| `--unreal` | | Pictures by Unreal Engine, once it connects to `--unreal-port` (7830). |
| `--webots FOLDER` | `WEBOTS_HOME`, or the usual place | Where Webots is. |
| `--minutes` | 15 | Length of the run. |
| `--seed` | 1 | The same seed gives the same drive. |
| `--grid` | | A made-up grid and random turns instead of the real streets. |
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

- **Trips:** each car takes the fastest way to a destination at least 600 m away, parks there for 15 to
  40 seconds and goes on to the next one. It keeps to one-way streets and stops at red lights.
- **Camera and LiDAR** (10 Hz, 1280x720 and 32 x 1024 points up to 80 m) from Webots. SUMO moves the car;
  Webots only looks. If it falls behind, frames are skipped and counted, and the rest goes on.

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

With `car-1 vss` instead of `car-1`, every line is one VSS signal:

```text
{"sensor":"vss","time_us":1798483200100000,"path":"Vehicle.Speed","value":42.17}
```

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
- The place is flat. The number of lanes, the timing of the traffic lights and the height of most
  buildings are made up; see [the map data](src/vehicle_sim/places/README.md).
- The fronts of the houses are drawn, not photographed: they are not the real ones. There are no people,
  parked cars or bicycles yet.
- The 3D boxes are where the simulator knows that things are; nothing detects them. The sound of the car
  is made up from its speed and pedals.
- `vehicle-sim`, the one that writes files, still uses a made-up grid of streets.
- The errors of GPS and IMU are typical of automotive parts, not those of a given product. There
  are no tunnels or lost satellites, and the car body does not lean.
- Most VSS values outside the drive are made up. The weather is always the same, and an actuator moves at once.
- The CSV files have neither GPS errors nor IMU.

## Tests

```bash
uv run pytest
uv run ruff check
```

With `WEBOTS_HOME` set, the tests also check the LiDAR in Webots.

## Licence

The code is MIT. The map data is © OpenStreetMap contributors, under the ODbL. The
[car model](src/vehicle_sim/models/README.md) is by Cyberbotics, under CC BY 4.0.
The [VSS catalogue](src/vehicle_sim/vss/README.md) is by COVESA, under the MPL 2.0.
