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
    SplitContainer,
    SplitItem,
    ThreeDeeCameraState,
    ThreeDeeConfig,
    ThreeDeePanel,
)

TARGET = Path(__file__).parents[1] / "layouts/one-car.json"


def view(title: str, distance: float, phi: float, topics: dict) -> ThreeDeePanel:
    """The first car from behind, however it turns."""
    return ThreeDeePanel(
        title=title,
        config=ThreeDeeConfig(
            follow_tf="car-1",
            fixed_frame="map",
            follow_mode="follow-pose",
            scene=BaseRendererSceneSettings(
                background_color="#10161f", transforms=BaseRendererTransforms(visible=False)
            ),
            camera_state=ThreeDeeCameraState(
                perspective=True, distance=distance, phi=phi, theta_offset=90, fovy=55,
                near=0.5, far=5000,
                target=(0, 0, 0), target_offset=(4, 0, 0), target_orientation=(0, 0, 0, 1),
            ),
            topics=topics,
        ),
    )  # fmt: skip


def main() -> None:
    shown = BaseRendererSceneUpdateTopicSettings(visible=True)
    hidden = BaseRendererSceneUpdateTopicSettings(visible=False)
    points = BaseRendererPointCloudTopicSettings(
        visible=True, point_size=3, color_mode="colormap", color_map="turbo", color_field="z"
    )
    no_points = BaseRendererPointCloudTopicSettings(visible=False)
    places = ("/scene", "/scene/lights", "/scene/trip")
    behind = view(
        "Car", 16, 70,
        {topic: shown for topic in (*places, "/scene/cars")} | {"/car-1/lidar": no_points},
    )  # fmt: skip
    lidar = view(
        "LiDAR", 45, 50,
        {topic: hidden for topic in places} | {"/scene/cars": shown, "/car-1/lidar": points},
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
        title="Map", config=MapConfig(layer="map", follow_topic="/fleet/gps", zoom_level=16)
    )
    left = SplitContainer(
        direction="column",
        items=[
            SplitItem(proportion=3, content=behind),
            SplitItem(proportion=2, content=street_map),
        ],
    )
    right = SplitContainer(
        direction="column", items=[SplitItem(content=camera), SplitItem(content=lidar)]
    )
    content = SplitContainer(items=[SplitItem(content=left), SplitItem(content=right)])
    TARGET.parent.mkdir(exist_ok=True)
    TARGET.write_text(Layout(content=content).to_json() + "\n")


if __name__ == "__main__":
    main()
