"""Write the layout for Foxglove: ``uv run python tools/make_layout.py``."""

from pathlib import Path

from foxglove.layouts import (
    BaseRendererPointCloudTopicSettings,
    BaseRendererSceneSettings,
    BaseRendererSceneUpdateTopicSettings,
    BaseRendererTransforms,
    ImageConfig,
    ImageModeConfig,
    ImagePanel,
    Layout,
    MapConfig,
    MapPanel,
    PlotConfig,
    PlotPanel,
    PlotSeries,
    SplitContainer,
    SplitItem,
    ThreeDeeCameraState,
    ThreeDeeConfig,
    ThreeDeePanel,
)

TARGET = Path(__file__).parents[1] / "layouts/one-car.json"


def main() -> None:
    shown = BaseRendererSceneUpdateTopicSettings(visible=True)
    lidar = BaseRendererPointCloudTopicSettings(
        visible=True, point_size=3, color_mode="colormap", color_map="turbo", color_field="z"
    )
    scene = ThreeDeePanel(
        title="3D",
        config=ThreeDeeConfig(
            follow_tf="car-1",
            fixed_frame="map",
            follow_mode="follow-pose",
            scene=BaseRendererSceneSettings(
                background_color="#1b2430", transforms=BaseRendererTransforms(visible=False)
            ),
            camera_state=ThreeDeeCameraState(
                perspective=True, distance=45, phi=62, theta_offset=90, fovy=50, near=0.5, far=5000,
                target=(0, 0, 0), target_offset=(6, 0, 0), target_orientation=(0, 0, 0, 1),
            ),
            topics={
                "/scene": shown, "/scene/cars": shown, "/scene/lights": shown,
                "/scene/trip": shown, "/car-1/lidar": lidar,
            },
        ),
    )  # fmt: skip
    camera = ImagePanel(
        title="Camera",
        config=ImageConfig(
            image_mode=ImageModeConfig(
                image_topic="/car-1/camera", calibration_topic="/car-1/calibration"
            )
        ),
    )
    street_map = MapPanel(
        title="GPS", config=MapConfig(layer="map", follow_topic="/fleet/gps", zoom_level=16)
    )
    plot = PlotPanel(
        title="Speed and pedals",
        config=PlotConfig(
            paths=[
                PlotSeries(value="/car-1/signals.speed_kmh", label="Speed, km/h"),
                PlotSeries(value="/car-1/signals.accelerator_percent", label="Accelerator, %"),
            ],
            following_view_width=60,
        ),
    )
    side = SplitContainer(
        direction="column",
        items=[SplitItem(content=panel) for panel in (camera, street_map, plot)],
    )
    content = SplitContainer(
        items=[SplitItem(proportion=2, content=scene), SplitItem(proportion=1, content=side)]
    )
    TARGET.parent.mkdir(exist_ok=True)
    TARGET.write_text(Layout(content=content).to_json() + "\n")


if __name__ == "__main__":
    main()
