"""Exercise the renderer contract with an engine independent of VecView's canvases."""

import xml.etree.ElementTree as ET
from collections.abc import Sequence

import numpy as np
import pytest
import svg

from vecview import (
    Animation,
    Camera,
    ObliqueCamera,
    OrthographicCamera,
    Part,
    PerspectiveCamera,
    Scene,
)
from vecview.animation import Track
from vecview.rendering import DrawCall, Drawing
from vecview.rendering.python import PythonEngine

SVG = "{http://www.w3.org/2000/svg}"


class MarkerProjection:
    def __init__(self, x: float):
        self.x = x
        self.paints = 0

    def bbox(self):
        return np.array([self.x, 0.0]), np.array([self.x + 2, 2.0])

    def drawing(self) -> Drawing:
        self.paints += 1
        return Drawing(
            [svg.Circle(id="marker", r=1)],
            [(7, svg.Use(href="#marker", x=self.x, id="placed-marker"))],
        )


class MarkerEngine:
    def __init__(self):
        self.requests = []
        self.projections = []

    def project(self, camera: Camera, calls: Sequence[DrawCall], *, tolerance: float):
        self.requests.append((camera, list(calls), tolerance))
        (sphere,) = calls
        projection = MarkerProjection(float(np.asarray(sphere.args[1])[0]))
        self.projections.append(projection)
        return projection


def test_engine_receives_placed_calls_and_controls_bounds_and_still_exports(tmp_path):
    engine = MarkerEngine()
    front = OrthographicCamera.isometric(20)
    side = ObliqueCamera.cabinet(10)
    scene = Scene(front, cameras={"side": side}, engine=engine, tolerance=0.25, pad=2)
    part = Part()
    part.sphere(2, (0, 0, 0), 1, fill="red", id="ball", class_="atom")
    scene.place(5, part, at=(4, 0, 0), class_="cell", id="one")
    assert not engine.requests

    np.testing.assert_array_equal(scene.bbox("side"), [[4, 0], [6, 2]])
    camera, (call,), tolerance = engine.requests[-1]
    assert camera is side and tolerance == 0.25
    assert (call.method, call.args[0], call.kwargs["id"], call.classes) == (
        "sphere",
        7,
        "one-ball",
        ("atom", "cell"),
    )
    assert engine.projections[-1].paints == 0

    view = scene.with_camera("side")
    assert view.engine is scene.engine
    root = ET.fromstring(str(view.render(background="white")))
    assert root.get("viewBox") == "2.0 -2.0 6.0 6.0"
    assert [element.tag for element in root] == [SVG + "defs", SVG + "rect", SVG + "use"]
    assert root[-1].get("href") == "#marker"
    assert view.save(tmp_path / "view.svg").read_text() == view.to_svg_document()
    assert all(camera is side for camera, _, _ in engine.requests)

    scene.engine = MarkerEngine()
    scene.render()
    assert scene.engine.requests[-1][0] is front
    assert view.engine is engine


@pytest.mark.parametrize("callback", [False, True])
def test_animation_uses_the_frame_engine_with_sampled_camera_and_geometry(callback):
    front, side = OrthographicCamera.isometric(20), ObliqueCamera.cabinet(10)
    engine = MarkerEngine()
    scene = Scene(Track(lambda t: front if t < 1 else side), engine=engine)
    scene.sphere(7, Track(lambda t: (t, 0, 0)), 1)
    animation = Animation(scene.at if callback else scene, duration=1, fps=1, view_box=(0, 0, 5, 5))

    root = ET.fromstring(animation.to_svg_document())
    assert root.find(f".//{SVG}circle[@id='marker']") is not None
    assert root.find(f".//{SVG}animate") is not None
    assert [req[0] for req in engine.requests] == [front, side]
    assert [frame.x for frame in engine.projections] == [0, 1]
    assert all(frame.paints == 1 for frame in engine.projections)
    assert scene.at(0.5).engine is engine


def test_projected_ids_must_be_unique_across_definitions_and_layers():
    with pytest.raises(ValueError, match="ids must be unique"):
        Drawing([svg.G(id="shared")], [(1, svg.G(id="shared"))])


@pytest.mark.parametrize(
    "camera", [OrthographicCamera.isometric(20), PerspectiveCamera(35, 25, 20, distance=10)]
)
def test_explicit_python_engine_matches_the_default(camera):
    scene = Scene(camera)
    scene.sort_by_depth(1)
    scene.sphere(1, (0, 0, 0), 1, fill="red", id="ball")
    scene.polyline(1, [(-2, 0, 0), (2, 0, 0)], stroke="black", id="line")
    expected = scene.to_svg_document()
    scene.engine = PythonEngine()
    assert scene.to_svg_document() == expected
