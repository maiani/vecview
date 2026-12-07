from fractions import Fraction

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
    key = a._cache_key()
    assert isinstance(key, bytes) and key == scene(points.copy())._cache_key()
    assert scene(points, "blue")._cache_key() != key
    points[1, 0] = 2
    assert a._cache_key() != key
    key = a._cache_key()
    a.camera = PerspectiveCamera(35, 25, 16, distance=8)
    assert a._cache_key() != key
    key = a._cache_key()
    a.pad += 1
    assert a._cache_key() != key


def test_svg_elements_count_by_their_markup():
    class Fragment(svg.Element):
        """Prerendered markup, as a TeX label arrives in a slot."""

        element_name = "g"

        def __init__(self, markup: str) -> None:
            self.markup = markup

        def as_str(self) -> str:
            return self.markup

    def scene(width=10, label="<g><path d='M0 0h4'/></g>"):
        s = Scene(OrthographicCamera(30, 25, 16))
        s.add_def(svg.Pattern(id="grid", width=width, height=width))
        s.add(0, svg.Rect(width=width, height=10, fill="url(#grid)"))
        s.slot(1, (0, 0, 0), 4, 2, id="label", content=Fragment(label))
        return s

    key = scene()._cache_key()
    assert isinstance(key, bytes) and key == scene()._cache_key()
    assert scene(width=12)._cache_key() != key
    assert scene(label="<g><path d='M0 0h5'/></g>")._cache_key() != key


def test_uncertain_scene_inputs_require_rendering():
    class CustomEngine(PythonEngine):
        pass

    s = Scene(OrthographicCamera(0, 20, 20), engine=CustomEngine())
    assert s._cache_key() is None
    s.engine = PythonEngine()
    s.polygon(0, [[0, 0, 0], [1, 0, 0], [1, 1, 0]], stroke_width=Fraction(1, 2))
    assert s._cache_key() is None
    animated = Scene(Track(lambda t: OrthographicCamera(t, 20, 20)))
    assert animated._cache_key() is None


def test_cache_modes_restore_and_cover_save(tmp_path, monkeypatch):
    from vecview import render_cache

    scene = Scene(OrthographicCamera(30, 25, 16))
    scene.polygon(1, [[0, 0, 0], [1, 0, 0], [1, 1, 0]])
    original = Scene.render
    calls = []

    def render(self, camera=None, **options):
        calls.append(camera)
        return original(self, camera, **options)

    monkeypatch.setattr(Scene, "render", render)
    monkeypatch.setenv("SVG_CACHE_DIR", "off")
    with render_cache(cache_dir=tmp_path):
        expected = scene.to_svg_document()
        assert scene.save(tmp_path / "view.svg").read_text() == expected
        assert len(calls) == 1
        with render_cache("off"):
            assert scene.to_svg_document() == expected
        with render_cache("refresh"):
            assert scene.to_svg_document() == expected
        assert scene.to_svg_document() == expected
        assert len(calls) == 3
        assert (
            scene.save(tmp_path / "other.svg", OrthographicCamera(15, 20, 10)).read_text()
            != expected
        )
    assert scene.to_svg_document() == expected
    assert len(calls) == 5


def test_bypass_preserves_a_damaged_record_and_reuse_repairs_it(tmp_path):
    from vecview import render_cache

    scene = Scene(OrthographicCamera(30, 25, 16))
    scene.polygon(1, [[0, 0, 0], [1, 0, 0], [1, 1, 0]])
    with render_cache(cache_dir=tmp_path):
        expected = scene.to_svg_document()
        (record,) = (tmp_path / "vecview").glob("*.svg")
        original = record.read_bytes()
        record.write_bytes(b"partial")
        with render_cache("off"):
            assert scene.to_svg_document() == expected
        assert record.read_bytes() == b"partial"
        assert scene.to_svg_document() == expected
        assert record.read_bytes() == original


def test_the_cache_is_on_by_default_and_follows_the_variable(tmp_path, monkeypatch):
    from vecview import _cache_policy

    scene = Scene(OrthographicCamera(30, 25, 16))
    scene.polygon(1, [[0, 0, 0], [1, 0, 0], [1, 1, 0]])
    monkeypatch.setattr(_cache_policy, "_platform_root", lambda: tmp_path / "platform")
    monkeypatch.delenv("SVG_CACHE_DIR")
    expected = scene.to_svg_document()
    assert len(list((tmp_path / "platform" / "vecview").glob("*.svg"))) == 1
    monkeypatch.setenv("SVG_CACHE_DIR", str(tmp_path / "chosen"))
    assert scene.to_svg_document() == expected
    assert len(list((tmp_path / "chosen" / "vecview").glob("*.svg"))) == 1


def test_off_in_the_environment_holds_unless_a_block_names_a_folder(tmp_path, monkeypatch):
    from vecview import _cache_policy, render_cache

    scene = Scene(OrthographicCamera(30, 25, 16))
    scene.polygon(1, [[0, 0, 0], [1, 0, 0], [1, 1, 0]])
    monkeypatch.setattr(_cache_policy, "_platform_root", lambda: tmp_path / "platform")
    for mode in ("use", "refresh"):
        with render_cache(mode):
            scene.save(tmp_path / "view.svg")
    assert not (tmp_path / "platform").exists()
    with render_cache(cache_dir=tmp_path / "named"):
        scene.save(tmp_path / "view.svg")
    assert len(list((tmp_path / "named" / "vecview").glob("*.svg"))) == 1
