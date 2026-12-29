"""Write the layouts for Foxglove: ``uv run python tools/make_layout.py``.

It is the format that *Import from file* reads. The one of ``foxglove.layouts`` is another.
"""

import json
from itertools import count
from pathlib import Path

FOLDER = Path(__file__).parents[1] / "layouts"
CAR = "selected"  # the one that the parameter selected_car names
number = count(1)
panels: dict[str, dict] = {}


def panel(kind: str, title: str | None = None, **settings) -> str:
    name = f"{kind}!p{next(number)}"
    panels[name] = settings | ({"foxglovePanelTitle": title} if title else {})
    return name


def row(first, second, share: float = 50) -> dict:
    return {"direction": "row", "first": first, "second": second, "splitPercentage": share}


def column(first, second, share: float = 50) -> dict:
    return row(first, second, share) | {"direction": "column"}


def view(title: str, distance: float, phi: float, sky: str, shown: list[str]) -> str:
    """The selected car from behind, however it turns."""
    topics = {
        topic: {"visible": topic in shown, "showOutlines": topic.endswith("/boxes")}
        for topic in ("/scene", "/scene/cars", "/scene/lights", "/scene/trip", f"/{CAR}/boxes",
                      f"/{CAR}/lidar")
    }  # fmt: skip
    topics[f"/{CAR}/lidar"] |= {
        "pointSize": 3, "colorMode": "colormap", "colorMap": "turbo", "colorField": "z",
    }  # fmt: skip
    return panel(
        "3D", title,
        followTf=CAR, fixedFrame="map", followMode="follow-pose", topics=topics, layers={},
        scene={"backgroundColor": sky, "transforms": {"visible": False}, "labelScaleFactor": 0.24},
        cameraState={
            "perspective": True, "distance": distance, "phi": phi, "thetaOffset": 90, "fovy": 55,
            "near": 0.5, "far": 5000, "target": [0, 0, 0], "targetOffset": [4, 0, 0],
            "targetOrientation": [0, 0, 0, 1],
        },
    )  # fmt: skip


def gauge(title: str, value: str, low: float, high: float, reverse: bool = False) -> str:
    return panel("Gauge", title, path=f"/{CAR}/signals.{value}", minValue=low, maxValue=high,
                 colorMode="colormap", colorMap="red-yellow-green", reverse=reverse)  # fmt: skip


def bulb(title: str, path: str, rules: list[tuple[str, str, str]]) -> str:
    return panel(
        "Indicator", title, path=path, style="bulb", fallbackColor="#505860", fallbackLabel="–",
        rules=[{"operator": "=", "rawValue": value, "color": color, "label": label}
               for value, color, label in rules],
    )  # fmt: skip


def plot(title: str, *lines: tuple[str, str]) -> str:
    return panel(
        "Plot", title, xAxisVal="timestamp", showLegend=True, isSynced=True, followingViewWidth=60,
        paths=[{"value": f"/{CAR}/{path}", "label": label, "enabled": True,
                "timestampMethod": "receiveTime"} for path, label in lines],
    )  # fmt: skip


def drive(unreal: bool) -> dict:
    everything = ["/scene", "/scene/cars", "/scene/lights", "/scene/trip", f"/{CAR}/boxes"]
    if unreal:
        behind = panel("Image", "Car", imageMode={"imageTopic": f"/{CAR}/chase"})
    else:
        behind = view("Car", 11, 74, "#9fc3e6", everything)
    lidar = view("LiDAR", 45, 50, "#0b0f16", ["/scene/cars", f"/{CAR}/boxes", f"/{CAR}/lidar"])
    camera = panel("Image", "Camera", imageMode={
        "imageTopic": f"/{CAR}/camera", "calibrationTopic": f"/{CAR}/calibration",
    })  # fmt: skip
    street_map = panel("map", "Map", layer="map", followTopic="/fleet/gps", zoomLevel=16)
    choose = panel("Parameters", "Choose a car: selected_car")
    return row(column(behind, row(street_map, choose, 66), 64), column(camera, lidar), 58)


def cars(unreal: bool) -> dict:
    """One car at a time: choose it, see through its cameras and read its data."""
    choose = panel("Parameters", "Choose a car: selected_car")
    table = panel("Table", "All the cars", topicPath="/fleet/cars.cars[:]")
    camera = panel("Image", "Camera of the selected car", imageMode={
        "imageTopic": f"/{CAR}/camera", "calibrationTopic": f"/{CAR}/calibration",
    })  # fmt: skip
    signals = panel("RawMessages", "Signals of the selected car", topicPath=f"/{CAR}/signals")
    imu = panel("RawMessages", "IMU of the selected car", topicPath=f"/{CAR}/imu")
    pictures = camera
    if unreal:
        chase = panel("Image", "Selected car from behind", imageMode={
            "imageTopic": f"/{CAR}/chase",
        })  # fmt: skip
        pictures = column(chase, camera)
    return row(column(choose, table, 22), row(pictures, column(signals, imu), 68), 30)


def vss() -> dict:
    """All that VSS knows of the selected car, and a place to set its actuators."""
    every = f"/{CAR}/vss_table.signals[:]"
    orders = panel("Parameters", "Choose a car, an actuator and its value")
    events = panel("RosOut", "What happened", topicToRender="/events", minLogLevel=1,
                   searchTerms=[])  # fmt: skip
    actuators = panel("Table", "Actuators: these can be set",
                      topicPath=every + '{kind=="actuator"}')  # fmt: skip
    table = panel("Table", "Every VSS signal", topicPath=every)
    tree = panel("RawMessages", "The same as a tree", topicPath=f"/{CAR}/vss.Vehicle")
    return row(column(orders, column(events, tree, 30), 30), column(table, actuators), 38)


def dashboard() -> dict:
    gauges = row(
        row(gauge("Speed, km/h", "speed_kmh", 0, 60, True),
            gauge("Accelerator, %", "accelerator_percent", 0, 100, True)),
        gauge("Brake, kPa", "brake_kpa", 0, 4000, True), 66,
    )  # fmt: skip
    colors = {"red": "#e5342b", "yellow": "#f2b705", "green": "#2fbf5b"}
    bulbs = row(
        bulb("Light ahead", f"/{CAR}/state.light_ahead",
             [(name, color, name) for name, color in colors.items()]),
        row(bulb("Indicator", f"/{CAR}/state.indicator",
                 [("left", "#f2b705", "◀ left"), ("right", "#f2b705", "right ▶")]),
            bulb("Motion", f"/{CAR}/state.motion",
                 [("moving", "#2fbf5b", "moving"), ("stopped", "#e5342b", "stopped"),
                  ("parked", "#4b8fe2", "parked")])), 34,
    )  # fmt: skip
    states = panel(
        "StateTransitions", "On the way", isSynced=True,
        paths=[{"value": f"/{CAR}/state.{value}", "label": label, "enabled": True,
                "timestampMethod": "receiveTime"}
               for value, label in (("motion", "Motion"), ("light_ahead", "Light ahead"),
                                    ("indicator", "Indicator"), ("destination", "Destination"))],
    )  # fmt: skip
    plots = column(
        plot("Speed and pedals", ("signals.speed_kmh", "Speed, km/h"),
             ("signals.accelerator_percent", "Accelerator, %")),
        plot("IMU", ("imu.accel_x_mps2", "Forwards, m/s²"), ("imu.accel_y_mps2", "Left, m/s²"),
             ("imu.gyro_z_dps", "Turning, °/s")),
    )  # fmt: skip
    return column(row(gauges, bulbs, 55), row(plots, states, 55), 36)


def diagnostics() -> dict:
    summary = panel("DiagnosticSummary", "Diagnostics – summary", minLevel=0, pinnedIds=[],
                    hardwareIdFilter="", topicToRender="/diagnostics", sortByLevel=True,
                    secondsUntilStale=5)  # fmt: skip
    detail = panel("DiagnosticStatusPanel", "Diagnostics – camera", topicToRender="/diagnostics",
                   selectedHardwareId=CAR, selectedName="Camera", secondsUntilStale=5)  # fmt: skip
    log = panel("RosOut", "Events", topicToRender="/events", minLogLevel=1, searchTerms=[])
    audio = panel("Audio", "Audio", topic=f"/{CAR}/audio", volume=0.5, muted=False,
                  color="#b56be0", slidingViewWidth=10)  # fmt: skip
    info = panel("SourceInfo", "Data source info")
    raw = panel("RawMessages", "State of the car", topicPath=f"/{CAR}/state")
    return row(column(summary, column(detail, audio, 60), 36), column(log, row(raw, info, 40), 45))


def write(name: str, unreal: bool) -> None:
    global number
    number = count(1)
    panels.clear()
    tabs = [
        ("Drive", drive(unreal)),
        ("Cars", cars(unreal)),
        ("VSS", vss()),
        ("Dashboard", dashboard()),
        ("Diagnostics", diagnostics()),
    ]
    tab = panel("Tab", activeTabIdx=0,
                tabs=[{"title": title, "layout": layout} for title, layout in tabs])  # fmt: skip
    layout = {"configById": panels, "globalVariables": {}, "userNodes": {},
              "playbackConfig": {"speed": 1}, "layout": tab}  # fmt: skip
    FOLDER.mkdir(exist_ok=True)
    (FOLDER / name).write_text(json.dumps(layout, indent=1, ensure_ascii=False) + "\n")


def main() -> None:
    write("one-car.json", unreal=False)
    write("unreal.json", unreal=True)


if __name__ == "__main__":
    main()
