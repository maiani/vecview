import numpy as np
import svg

from vecview import OrthographicCamera, PerspectiveCamera, Scene
from vecview.animation import Track
from vecview.rendering.python import PythonEngine


def test_key_tracks_static_render_inputs():
    def scene(points, fill="red"):
        s = Scene(OrthographicCamera(30, 25, 16))
        s.polygon(1, points, fill=fill)
        return s

    points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0]], dtype=float)
    a = scene(points)
    key = a.svg_cache_key()
    assert isinstance(key, bytes) and key == scene(points.copy()).svg_cache_key()
    assert scene(points, "blue").svg_cache_key() != key
    points[1, 0] = 2
    assert a.svg_cache_key() != key
    key = a.svg_cache_key()
    a.camera = PerspectiveCamera(35, 25, 16, distance=8)
    assert a.svg_cache_key() != key
    key = a.svg_cache_key()
    a.pad += 1
    assert a.svg_cache_key() != key


def test_uncertain_scene_inputs_require_rendering():
    class CustomEngine(PythonEngine):
        pass

    s = Scene(OrthographicCamera(0, 20, 20), engine=CustomEngine())
    assert s.svg_cache_key() is None
    s.engine = PythonEngine()
    s.add(0, svg.Rect(width=10, height=10))
    assert s.svg_cache_key() is None
    animated = Scene(Track(lambda t: OrthographicCamera(t, 20, 20)))
    assert animated.svg_cache_key() is None
