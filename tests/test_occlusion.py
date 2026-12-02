"""Exact visibility: ``sort_by_depth(layer)``.

Visibility is checked as geometry: a clip region must contain the points where
its element is in front, and exclude the points where something else is.
"""

from __future__ import annotations

import re

import numpy as np
import pytest
import shapely
import svg

import vecview
from vecview import OrthographicCamera, Scene, surface_faces

pytest.importorskip("contourpy")

CAM = OrthographicCamera(35.0, 24.0, 40.0)


def scene(sort: bool = True) -> Scene:
    """A scene whose layer 0 is depth-sorted, or, for comparison, drawn in order."""
    out = Scene(CAM)
    if sort:
        out.sort_by_depth(0)
    return out


def clip_region(document: svg.SVG, clip_id: str) -> shapely.Geometry:
    """The region of a ``<clipPath>``, as shapely sees it, with even-odd holes."""
    defs = next(el for el in document.elements or [] if isinstance(el, svg.Defs))
    clip = next(el for el in defs.elements or [] if el.id == clip_id)
    (path,) = clip.elements or []
    return path_region(path)


def shown_region(document: svg.SVG, name: str) -> shapely.Geometry:
    """Where an element shows: its clip path, or the path it was redrawn as."""
    element = by_id(document)[name]
    if element.clip_path is not None:
        return clip_region(document, f"{name}-visible")
    assert isinstance(element, svg.Path)
    return path_region(element)


def path_region(path: svg.Path) -> shapely.Geometry:
    """The region a ``<path>`` of straight closed subpaths fills, with even-odd holes."""
    rings, ring = [], []
    for cmd in path.d or []:
        if isinstance(cmd, svg.M) and ring:
            rings.append(ring)
            ring = []
        if hasattr(cmd, "x"):
            ring.append((cmd.x, cmd.y))
    rings.append(ring)
    region = shapely.Polygon()
    for r in rings:
        region = region.symmetric_difference(shapely.Polygon(r))
    return region


def by_id(document: svg.SVG) -> dict[str, svg.Element]:
    return {el.id: el for el in document.elements or [] if getattr(el, "id", None)}


class TestSurfaces:
    def test_untouched_wholly_clipped_and_dropped(self) -> None:
        s = scene()
        near = 3.0 * CAM.view
        s.sphere(0, near, 1.0, fill="#c33", id="front")
        s.sphere(0, -3.0 * CAM.view, 0.5, fill="#33c", id="hidden")  # behind, inside
        s.sphere(0, -3.0 * CAM.view + (0, 0, 1.3), 0.6, fill="#3c3", id="partly")
        s.sphere(0, (6, -6, 0), 0.5, fill="#999", id="apart")
        elements = by_id(s.render())
        assert "hidden" not in elements
        assert elements["front"].clip_path is None and elements["apart"].clip_path is None
        assert elements["partly"].clip_path == "url(#partly-visible)"

    def test_crossing_planes_each_show_where_they_are_in_front(self) -> None:
        """No order of whole planes draws a cross; clipping does."""
        s = scene()
        a = [(-1, 0, -1), (1, 0, -1), (1, 0, 1), (-1, 0, 1)]  # y = 0
        b = [(0, -1, -1), (0, 1, -1), (0, 1, 1), (0, -1, 1)]  # x = 0
        s.polygon(0, a, fill="#f4d03f", id="a")
        s.polygon(0, b, fill="#58d68d", id="b")
        document = s.render()
        regions = {k: shown_region(document, k) for k in "ab"}
        for k in "ab":
            # Halfway out along each of the plane's two in-plane wings, one wing
            # is in front of the other plane and one behind it.
            pts = [(0.5, 0, 0.5), (-0.5, 0, 0.5)] if k == "a" else [(0, 0.5, 0.5), (0, -0.5, 0.5)]
            depth = CAM.depth(pts)
            nearer, farther = (pts[0], pts[1]) if depth[0] > depth[1] else (pts[1], pts[0])
            x, y = CAM.at(nearer)
            assert regions[k].contains(shapely.Point(x, y))
            x, y = CAM.at(farther)
            other = "b" if k == "a" else "a"
            if regions[other].contains(shapely.Point(x, y)):
                assert not regions[k].contains(shapely.Point(x, y))

    def test_a_bond_into_an_atom_stops_at_its_surface(self) -> None:
        s = scene()
        atom = 0.5 * CAM.view  # turned toward the camera, so it covers the bond's end
        s.sphere(0, atom, 0.6, fill="#c33", id="atom")
        s.cylinder(0, atom, atom + np.array([2.0, 0, 0]), 0.15, ends=False, fill="#999", id="bond")
        region = clip_region(s.render(), "bond-visible")
        x, y = CAM.at(atom)
        assert not region.contains(shapely.Point(x, y))
        x, y = CAM.at(atom + np.array([1.5, 0, 0]))
        assert region.contains(shapely.Point(x, y))

    def test_translucent_surfaces_hide_nothing(self) -> None:
        s = scene()
        s.sphere(0, 3.0 * CAM.view, 1.0, fill="#c33", fill_opacity=0.4, id="glass")
        s.sphere(0, -3.0 * CAM.view, 0.5, fill="#33c", id="behind")
        elements = by_id(s.render())
        assert elements["behind"].clip_path is None

    def test_neighbouring_pieces_of_one_tube_do_not_clip_each_other(self) -> None:
        s = scene()
        line = np.column_stack([np.linspace(0, 4, 30), np.zeros(30), np.zeros(30)])
        s.tube(0, line, 0.1, fill="#e67e22", stroke="#333", id="wire")
        assert "clipPath" not in s.to_svg_document()

    def test_a_coil_passes_behind_an_unsliced_core(self) -> None:
        s = scene()
        s.cylinder(0, (0, 0, -1), (0, 0, 1), 0.4, fill="#999", id="core")
        s.tube(0, vecview.helix((0, 0, -0.9), (0, 0, 1), 0.6, 0.6, 3), 0.05, fill="#c80", id="coil")
        document = s.to_svg_document()
        assert 'id="core" clip-path="url(#core-visible)"' in document
        assert re.search(r'id="coil-\d+" clip-path=', document)


class TestLines:
    def test_a_line_behind_a_sphere_is_cut_at_its_outline(self) -> None:
        s = scene()
        s.sphere(0, (0, 0, 0), 1.0, fill="#c33", id="ball")
        behind = -2.0 * CAM.view
        right, _ = CAM.screen_basis(CAM.view)
        s.polyline(
            0,
            [behind - 3 * right, behind + 3 * right],
            back={"stroke_dasharray": "3 2"},
            stroke="#000",
            id="ray",
        )
        elements = by_id(s.render())
        visible, hidden = elements["ray"], elements["ray-hidden"]
        assert isinstance(visible, svg.Path) and isinstance(hidden, svg.Path)
        assert hidden.stroke_dasharray == "3 2"
        ends = np.array([[c.x, c.y] for c in hidden.d or [] if hasattr(c, "x")])
        centre = np.array(CAM.at((0, 0, 0)))
        assert np.allclose(np.linalg.norm(ends - centre, axis=1), CAM.scale, atol=0.05)

    def test_both_parts_of_a_split_line_keep_its_classes(self) -> None:
        s = scene()
        s.sphere(0, (0, 0, 0), 1.0, fill="#c33", id="ball")
        behind = -2.0 * CAM.view
        right, _ = CAM.screen_basis(CAM.view)
        ray = [behind - 3 * right, behind + 3 * right]
        s.polyline(0, ray, back={"stroke_dasharray": "3 2"}, stroke="#000", id="ray", class_="ray")
        elements = by_id(s.render())
        assert elements["ray"].class_ == elements["ray-hidden"].class_ == ["ray"]

    def test_hidden_parts_are_dropped_without_a_back_style(self) -> None:
        s = scene()
        s.sphere(0, (0, 0, 0), 1.0, fill="#c33", id="ball")
        s.polyline(
            0, [-2.0 * CAM.view + (-3, 3, 0), -2.0 * CAM.view + (3, -3, 0)], stroke="#000", id="ray"
        )
        assert "ray-hidden" not in by_id(s.render())

    def test_an_unobstructed_line_is_left_alone(self) -> None:
        plain, sorted_ = scene(sort=False), scene()
        for s in (plain, sorted_):
            s.polyline(0, [(0, 0, 0), (1, 1, 1)], stroke="#000", id="ray")
        assert plain.to_svg_document() == sorted_.to_svg_document()

    def test_cell_edges_hidden_by_a_plane_disappear(self) -> None:
        s = scene()
        s.edges(
            0, vecview.box_faces((0, 0, 0), (2, 2, 2)), back={"stroke_dasharray": "2"}, id="cell"
        )
        s.polygon(0, vecview.rect_shape((0, 0, 0), (1, 0, 0), (0, 1, 0), 2, 2), fill="#58d", id="m")
        before = scene(sort=False)
        before.edges(
            0, vecview.box_faces((0, 0, 0), (2, 2, 2)), back={"stroke_dasharray": "2"}, id="cell"
        )
        before.polygon(
            0, vecview.rect_shape((0, 0, 0), (1, 0, 0), (0, 1, 0), 2, 2), fill="#58d", id="m"
        )

        def length(document: svg.SVG, ident: str) -> float:
            path = by_id(document)[ident]
            pts = [np.array([c.x, c.y]) for c in path.d or [] if hasattr(c, "x")]
            moves = [isinstance(c, svg.M) for c in path.d or [] if hasattr(c, "x")]
            return sum(
                float(np.linalg.norm(b - a))
                for a, b, new in zip(pts, pts[1:], moves[1:], strict=False)
                if not new
            )

        assert length(s.render(), "cell-back") < length(before.render(), "cell-back")


class TestContract:
    def test_output_is_deterministic(self) -> None:
        def build() -> str:
            s = scene()
            s.sphere(0, (0, 0, 0), 1.0, fill="#c33", id="a")
            s.cylinder(0, (0, 0, 0), (2, 1, 0.5), 0.2, fill="#999", id="b")
            return s.to_svg_document()

        assert build() == build()

    def test_exactness_is_replayed_for_another_camera(self) -> None:
        s = scene()
        s.sphere(0, (0, 0, 0), 1.0, fill="#c33", id="a")
        s.sphere(0, (1.2, 0, 0), 0.8, fill="#33c", id="b")
        other = vecview.ObliqueCamera.cabinet(40.0)
        rebuilt = Scene(other)
        rebuilt.sort_by_depth(0)
        rebuilt.sphere(0, (0, 0, 0), 1.0, fill="#c33", id="a")
        rebuilt.sphere(0, (1.2, 0, 0), 0.8, fill="#33c", id="b")
        assert str(s.render(other)) == str(rebuilt.render())


def test_every_clip_is_a_valid_polygon_at_its_written_precision() -> None:
    """Rounding a clip after simplifying it once folded a thin spike over itself."""
    s = scene()
    atom = 0.5 * CAM.view
    s.sphere(0, atom, 0.6, fill="#c33", stroke="#000", id="atom")
    s.cylinder(0, atom, atom + np.array([2.0, 0, 0]), 0.15, ends=False, fill="#999", id="bond")
    s.cylinder(0, (3, 0, -1), (3, 0, 1), 0.4, fill="#999", id="core")
    s.tube(0, vecview.helix((3, 0, -0.9), (0, 0, 1), 0.6, 0.6, 3), 0.05, fill="#c80", id="coil")
    document = s.render()
    defs = next(el for el in document.elements or [] if isinstance(el, svg.Defs))
    clips = [el for el in defs.elements or [] if isinstance(el, svg.ClipPath)]
    assert clips
    for clip in clips:
        (path,) = clip.elements or []
        rings, ring = [], []
        for cmd in path.d or []:
            if isinstance(cmd, svg.M) and ring:
                rings.append(ring)
                ring = []
            if hasattr(cmd, "x"):
                ring.append((cmd.x, cmd.y))
        rings.append(ring)
        for r in rings:
            assert shapely.Polygon(r).is_valid, clip.id


class TestFewerClipPaths:
    """A clip path only where clipping changes what shows."""

    def test_an_unstroked_polygon_is_redrawn_as_its_visible_part(self) -> None:
        s = scene()
        s.polygon(0, [(-1, 0, -1), (1, 0, -1), (1, 0, 1), (-1, 0, 1)], fill="#f4d03f", id="a")
        s.polygon(0, [(0, -1, -1), (0, 1, -1), (0, 1, 1), (0, -1, 1)], fill="#58d68d", id="b")
        document = s.render()
        assert not any(isinstance(el, svg.Defs) for el in document.elements or [])
        a = by_id(document)["a"]
        assert isinstance(a, svg.Path) and a.fill == "#f4d03f" and a.clip_path is None
        full = shapely.Polygon(CAM.project([(-1, 0, -1), (1, 0, -1), (1, 0, 1), (-1, 0, 1)]))
        assert 0.3 * full.area < path_region(a).area < 0.7 * full.area

    def test_a_stroked_mesh_that_does_not_fold_needs_no_clip(self) -> None:
        s = scene()
        x, y = np.meshgrid(np.linspace(-1, 1, 12), np.linspace(-1, 1, 12), indexing="ij")
        for face in surface_faces(x, y, 0.2 * np.sin(2 * x) * np.cos(2 * y)):
            s.polygon(0, face.points, fill="#88f", stroke="#88f", stroke_width=0.6, id=face.name)
        document = s.render()
        assert not any(isinstance(el, svg.Defs) for el in document.elements or [])
        assert len(by_id(document)) == 121

    def test_what_is_behind_a_hole_shows_through_it(self) -> None:
        s = scene()
        washer = vecview.annulus((0, 0), 0.5, 1.5, n=32)
        s.polygon(0, vecview.outlines.to_plane(washer), fill="#ccc", id="washer")
        # Behind the washer along the view: one seen through the hole, one under the ring.
        s.sphere(0, -CAM.view, 0.12, fill="#c33", id="ball")  # the hole is foreshortened
        s.sphere(0, (1, 0, 0) - 0.5 * CAM.view, 0.2, fill="#33c", id="hidden")
        s.polyline(0, [(0, 0, -2), (0, 0, 2)], stroke="#000", back={}, id="axis")
        elements = by_id(s.render())
        assert "hidden" not in elements
        assert elements["ball"].clip_path is None
        # The axis runs on, unbroken, through the hole; only the stretch under
        # the washer's ring is hidden.
        assert "axis-hidden" in elements
        washer_el = elements["washer"]
        assert isinstance(washer_el, svg.Path) and washer_el.fill_rule == "evenodd"

    def test_a_holed_face_is_clipped_to_what_shows_through_a_nearer_one(self) -> None:
        s = scene()
        washer = vecview.annulus((0, 0), 0.5, 1.5, n=32)
        s.polygon(0, vecview.outlines.to_plane(washer, origin=(0, 0, 1)), fill="#ccc", id="top")
        s.polygon(0, vecview.outlines.to_plane(washer), fill="#888", id="low")
        region = shown_region(s.render(), "low")
        # Part of the lower washer shows through the upper one's hole.
        assert region.area > 0
        x, y = CAM.at((1.0, 0, 1))  # on the upper washer's ring: covered there
        assert not region.contains(shapely.Point(x, y))

    def test_a_stroked_face_partly_hidden_keeps_its_clip(self) -> None:
        s = scene()
        near = 2.0 * CAM.view
        s.sphere(0, near, 0.5, fill="#c33", id="ball")
        s.polygon(
            0,
            [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)],
            fill="#ccc",
            stroke="#000",
            id="floor",
        )
        floor = by_id(s.render())["floor"]
        assert isinstance(floor, svg.Polygon) and floor.clip_path == "url(#floor-visible)"


def test_face_planes_keep_mixed_polygon_order_and_span_a_collapsed_quad():
    from vecview.rendering.python._canvas import _spanning_corners
    from vecview.shapes import Face

    rings = [
        [(0, 0), (2, 0), (1, 1)],
        [(0, 0), (0, 0), (1, 1), (-1, 1)],
        [(0, 0), (1, 0), (2, 1), (1, 3), (0, 1)],
        [(0, 0), (2, 0), (2, 1), (0, 1)],
    ]
    faces = [
        Face("face", np.column_stack((ring, np.full(len(ring), z))), np.array([0, 0, 1]))
        for z, ring in enumerate(rings)
    ]
    corners = _spanning_corners(faces)
    expected = [[0, 1, 2], [0, 2, 3], [0, 1, 3], [0, 1, 2]]
    for selected, face, indices in zip(corners, faces, expected, strict=True):
        np.testing.assert_array_equal(selected, face.points[indices])


@pytest.mark.parametrize("offset, clipped", [(0.0, True), (1e8, False)])
def test_overlapping_cylinders_with_and_without_usable_depth_planes(offset, clipped):
    drawing = Scene(OrthographicCamera(30, 20, 25))
    drawing.sort_by_depth(1)
    for i, name in enumerate(("rear", "front")):
        x = offset + 0.1 * i
        drawing.cylinder(1, (x, 0, 0), (x, 0, 1), 0.5, fill="black", id=name)

    # At the large offset the projected planes fall below the existing
    # determinant tolerance. Both cylinders are still drawn in depth order.
    groups = [el for el in drawing.render().elements if isinstance(el, svg.G)]
    assert [group.id for group in groups] == ["rear", "front"]
    assert groups[0].clip_path == ("url(#rear-visible)" if clipped else None)
    assert groups[1].clip_path is None


def test_planar_depth_bound_keeps_crossings_ties_and_curved_pairs():
    from vecview.rendering.python._occlusion import Piece, Surface, _possible_fronts

    outline = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    region = shapely.Polygon(outline)
    planes = [(0, 0, 0), (0, 0, -2), (1, 0, 0), (0, 0, 1e-9), None]
    surfaces = {
        i: Surface([Piece(outline, lambda xy: np.zeros(len(xy)), plane)], opaque=True)
        for i, plane in enumerate(planes)
    }
    regions = dict.fromkeys(surfaces, region)
    pairs = [(0, 4), (0, 1), (0, 2), (0, 3), (1, 0)]
    assert _possible_fronts(shapely, pairs, surfaces, regions, 1e-9, 0.4) == [
        (0, 4),
        (0, 2),
        (0, 3),
        (1, 0),
    ]
