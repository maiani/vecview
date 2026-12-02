"""Perspective geometry, clipping, and reuse of one scene across camera families."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vecview import Camera, OrthographicCamera, ParallelCamera, PerspectiveCamera, Region, Scene
from vecview.rendering.python._perspective import (
    clip_region,
    clip_runs,
    conic_arc,
    sphere_ellipse,
    sphere_hits,
    sphere_outline,
)
from vecview.rendering.python._perspective_surfaces import frustum_hits, frustum_outline
from vecview.shapes import Face


@pytest.fixture
def cam():
    return PerspectiveCamera(0, 0, 40, distance=5, near=1)


def world(cam, x, y, z):
    return cam.eye - z * cam._view + x * cam.right - y * cam.up


def test_camera_hierarchy_and_known_projection(cam):
    assert isinstance(cam, Camera) and not isinstance(cam, ParallelCamera)
    assert cam.at(world(cam, 1, 2, 4)) == pytest.approx((50, 100))
    assert cam.depth([cam.origin])[0] == pytest.approx(0)
    assert cam.depth([world(cam, 0, 0, 4)])[0] == pytest.approx(1)
    for name in ("direction", "plane_matrix", "foreshortening", "screen_basis"):
        assert not hasattr(cam, name)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"distance": 0},
        {"near": 0},
        {"near": 6},
        {"distance": math.inf},
        {"scale": -1},
        {"azim_deg": math.nan},
    ],
)
def test_invalid_cameras(kwargs):
    values = dict(azim_deg=20, elev_deg=30, scale=40, distance=5)
    values.update(kwargs)
    with pytest.raises(ValueError):
        PerspectiveCamera(**values)


def test_point_projection_rejects_outside_domain(cam):
    with pytest.raises(ValueError, match="near plane"):
        cam.at(world(cam, 0, 0, 0.5))
    assert np.isfinite(cam.at(world(cam, 0, 0, 1))).all()


def test_orthographic_limit():
    points = np.random.default_rng(5).normal(size=(30, 3))
    parallel = OrthographicCamera(31, 26, 40, origin=(1, 2, 3))
    perspective = PerspectiveCamera(31, 26, 40, distance=1e9, origin=(1, 2, 3))
    assert np.allclose(perspective.project(points), parallel.project(points), atol=1e-6)


def test_face_visibility_depends_on_position(cam):
    near = Face("near", np.array([[0, 1, 0], [1, 1, 0], [0, 1, 1]]), np.array([0, -1, 0]))
    far = Face("far", near.points + np.array([0, -2, 0]), near.normal)
    assert cam.visible([near, far]) == [near]


def test_plane_homography_matches_interior(cam):
    o, u, v = np.array([0, -1, -1]), np.array([2, 2, 0]), np.array([0, 0, 2])
    uv = np.random.default_rng(3).random((50, 2))
    h = cam._plane(o, u, v)
    q = np.column_stack([uv, np.ones(len(uv))]) @ h.T
    assert np.allclose(q[:, :2] / q[:, 2:], cam.project(o + uv[:, :1] * u + uv[:, 1:] * v))


def test_reciprocal_depth_is_affine_on_screen(cam):
    points = np.array(
        [world(cam, x, y, 3 + x + 0.2 * y) for x, y in np.random.default_rng(2).random((50, 2))]
    )
    xy = cam.project(points)
    a = np.column_stack([xy, np.ones(len(points))])
    q = cam._q(points)
    assert np.max(abs(a @ np.linalg.lstsq(a, q, rcond=None)[0] - q)) < 1e-12
    z = cam._z(points)
    assert np.max(abs(a @ np.linalg.lstsq(a, z, rcond=None)[0] - z)) > 1e-3


def test_line_clipping_keeps_disconnected_runs(cam):
    points = np.array([world(cam, -1, 0, 2), world(cam, 0, 0, 0), world(cam, 1, 0, 2)])
    runs = clip_runs(cam, points)
    assert len(runs) == 2
    assert cam._z(runs[0][-1:])[0] == pytest.approx(1)
    assert cam._z(runs[1][:1])[0] == pytest.approx(1)
    assert np.allclose(runs[0][-1], (points[0] + points[1]) / 2)


def test_polygon_clip_retains_holes_and_can_split_components(cam):
    # A planar U: cutting away its connecting bar leaves two regions.
    xy = np.array([[-2, 0], [2, 0], [2, 3], [1, 3], [1, 1], [-1, 1], [-1, 3], [-2, 3]])
    points = np.array([world(cam, x, 0, y) for x, y in xy])
    regions = clip_region(cam, points)
    assert len(regions) == 2
    assert all(np.all(cam._z(r.exterior) >= 1 - 1e-10) for r in regions)
    outer = np.array([world(cam, x, y, 2) for x, y in [(-2, -2), (2, -2), (2, 2), (-2, 2)]])
    inner = np.array([world(cam, x, y, 2) for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1)]])
    assert len(clip_region(cam, Region(outer, [inner]))[0].holes) == 1


def test_warped_polygon_renders_under_either_camera(cam):
    # A parallel camera draws any polygon through its vertices; so must perspective,
    # cutting one that crosses the near plane ring by ring.
    xyz = [(0, 0, 3), (1, 0, 3), (1, 1, 3.2), (0, 1, 3)]
    warped = [world(cam, *p) for p in xyz]
    crossing = [world(cam, *p) for p in [(0, 0, 0.5), *xyz[1:]]]
    for camera in (cam, OrthographicCamera(20, 30, 40)):
        scene = Scene(camera)
        scene.sort_by_depth(0)
        scene.polygon(0, warped, fill="#cccccc", stroke="black")
        scene.polygon(0, crossing, fill="#cccccc", stroke="black")
        scene.render()
    (region,) = clip_region(cam, np.array(crossing))
    assert len(region.exterior) == 5
    assert np.all(cam._z(region.exterior) >= 1 - 1e-10)


def test_unfilled_polygon_in_front_is_one_closed_path(cam):
    from xml.etree import ElementTree as ET

    square = [world(cam, x, y, 3) for x, y in [(0, 0), (1, 0), (1, 1), (0, 1)]]
    scene = Scene(cam)
    scene.polygon(0, square, fill="none", stroke="black", stroke_width=6, id="frame")
    (frame,) = [n for n in ET.fromstring(scene.to_svg_document()).iter() if n.get("id") == "frame"]
    assert frame.get("d").rstrip().endswith("Z")  # the first corner is joined too


def test_split_dashed_line_keeps_its_whole_stroke_style(cam):
    from xml.etree import ElementTree as ET

    scene = Scene(cam)
    scene.sort_by_depth(0)
    wall = [world(cam, x, y, 3) for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
    scene.polygon(0, wall, fill="#dddddd")
    scene.polyline(
        0,
        [world(cam, -2, 0, 4), world(cam, 2, 0, 2)],  # passes behind the wall, then in front
        stroke="black",
        stroke_dasharray="3 2",
        stroke_linecap="round",
        stroke_linejoin="round",
        back={"stroke": "grey"},
        id="ray",
    )
    root = ET.fromstring(scene.to_svg_document())
    groups = {n.get("id"): n for n in root.iter() if n.get("id") in ("ray", "ray-hidden")}
    assert set(groups) == {"ray", "ray-hidden"}
    for group in groups.values():
        assert len(group) and all(p.get("stroke-linecap") == "round" for p in group)


def test_conic_chord_bound():
    m = np.array([[100.0, 50, 0], [10, 0, 70], [2, 0.3, 0.2]])
    sampled = conic_arc(m, 0, math.tau, 0.08)
    t = np.linspace(0, math.tau, 2001)
    h = np.column_stack([np.ones(len(t)), np.cos(t), np.sin(t)]) @ m.T
    points = h[:, :2] / h[:, 2:]
    starts, delta = sampled[:-1], np.diff(sampled, axis=0)
    s = np.clip(
        np.einsum("nki,ki->nk", points[:, None] - starts, delta) / np.sum(delta**2, axis=1), 0, 1
    )
    distance = np.linalg.norm(points[:, None] - (starts + s[:, :, None] * delta), axis=2).min(
        axis=1
    )
    assert distance.max() <= 0.08


def test_sphere_depth_and_off_axis_ellipse(cam):
    center = world(cam, 0.7, 0.3, 3)
    xy, axes = sphere_ellipse(cam, center, 0.5)
    assert not np.allclose(xy, cam.at(center))
    t = np.linspace(0, math.tau, 50, endpoint=False)
    ring = xy + np.column_stack([np.cos(t), np.sin(t)]) @ axes.T
    rays = cam._rays(ring)
    w = cam.eye - center
    disc = (rays @ w) ** 2 - np.sum(rays**2, axis=1) * (w @ w - 0.25)
    assert np.max(abs(disc)) < 1e-12
    assert sphere_hits(cam, world(cam, 0, 0, 3), 1, np.array([[0.0, 0.0]]))[0] == pytest.approx(2)


def test_clipped_sphere_keeps_far_surface(cam):
    center = world(cam, 0, 0, 1)
    assert sphere_hits(cam, center, 0.75, np.array([[0.0, 0.0]]))[0] == pytest.approx(1.75)
    outline = sphere_outline(cam, center, 0.75, 0.05)
    assert np.max(np.linalg.norm(outline, axis=1)) == pytest.approx(150, abs=0.05)


def test_frustum_depth_caps_and_clipped_outline(cam):
    a, b = world(cam, 0, 0, 2), world(cam, 0, 0, 4)
    assert frustum_hits(cam, a, b, 1, 1, np.array([[0.0, 0.0]]))[0] == pytest.approx(2)
    assert np.isinf(frustum_hits(cam, a, b, 1, 1, np.array([[500.0, 0.0]]))[0])
    a = world(cam, 0, 0, 0.5)
    assert frustum_hits(cam, a, b, 1, 1, np.array([[0.0, 0.0]]))[0] == pytest.approx(4)
    outline = frustum_outline(cam, a, b, 1, 1, 0.05)
    assert np.max(np.linalg.norm(outline, axis=1)) == pytest.approx(200, abs=0.05)


def test_clipped_empty_scene_is_finite_but_authored_empty_still_errors(cam):
    scene = Scene(cam, pad=0)
    scene.sphere(0, world(cam, 0, 0, -2), 0.1)
    doc = scene.to_svg_document()
    assert 'viewBox="0.0 0.0 1.0 1.0"' in doc
    assert "nan" not in doc and "inf" not in doc
    with pytest.raises(ValueError, match="empty"):
        Scene(cam).render()


@pytest.mark.parametrize("sorted_layers", [False, True])
def test_all_calls_reproject_without_scene_changes(sorted_layers):
    from test_parts import draw

    camera = PerspectiveCamera(35, 24, 40, distance=6)
    direct = Scene(camera)
    reused = Scene(OrthographicCamera(35, 24, 40))
    for scene in (direct, reused):
        draw(scene)
        scene.arrow3d(
            7, (0, 0, 0), (0, 0, 1), 1, shaft_r=0.05, head_r=0.15, head_len=0.3, id="spin"
        )
        scene.line_arrow(
            7,
            [(0, 0, 0), (1, 0, 0), (1, 1, 0)],
            normal="camera",
            head_w=0.1,
            head_len=0.2,
            stroke="red",
            id="flow",
        )
        if sorted_layers:
            for layer in range(8):
                scene.sort_by_depth(layer)
    expected = direct.to_svg_document()
    assert reused.with_camera(camera).to_svg_document() == expected
    assert direct.to_svg_document() == expected
    assert 'data-vecview-plane="projective-v1"' in expected
    assert "nan" not in expected and "inf" not in expected


def test_perspective_frames_use_static_renderer(cam):
    from vecview import Animation

    def frame(t):
        scene = Scene(cam)
        scene.sphere(0, world(cam, t, 0, 3), 0.2, id="sphere")
        return scene

    animation = Animation(frame, duration=1, fps=2, view_box=(-100, -100, 200, 200))
    assert animation.frame(0.5).to_svg_document() == frame(0.5).to_svg_document()
    assert "sphere" in animation.to_svg_document()


def test_highlight_references_resolve_to_real_definitions(cam):
    from xml.etree import ElementTree as ET

    scene = Scene(cam)
    scene.sphere(0, (0, 0, 0), 0.5, fill="#c33", highlight="#fff", id="atom")
    root = ET.fromstring(scene.to_svg_document())
    atom = root.find(".//*[@id='atom']")
    assert atom is not None
    reference = atom.attrib["fill"]
    assert reference.startswith("url(#ball-") and reference.count("url(") == 1
    assert root.find(f".//*[@id='{reference[5:-1]}']") is not None


def test_edge_on_gaussian_and_plane_have_finite_viewports(cam):
    from xml.etree import ElementTree as ET

    scene = Scene(cam, pad=0)
    scene.gaussian(0, (0, 0, 0), (1, 0, 0), (0, 1, 0), 1, 1, id="spot", color="red")
    scene.plane(0, (0, 0, 0), (1, 0, 0), (0, 1, 0), id="plane")
    scene.sort_by_depth(0)
    root = ET.fromstring(scene.to_svg_document())
    assert all(float(root.attrib[k]) > 0 for k in ("width", "height"))
    assert root.find(".//*[@id='spot']") is None


@pytest.mark.parametrize("r1", [0, 0.3, 0.8])
def test_near_clipped_frustum_outline_contains_dense_surface_samples(cam, r1):
    import shapely

    from vecview._vec import convex_hull
    from vecview.rendering.python._perspective import circle_basis

    a, b = world(cam, -0.5, 0.3, 0.3), world(cam, 0.7, -0.2, 3)
    u, v = circle_basis(b - a, 1)
    angles = np.linspace(0, math.tau, 901)
    samples = np.vstack(
        [
            a
            + t * (b - a)
            + (0.5 + t * (r1 - 0.5)) * (np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v)
            for t in np.linspace(0, 1, 101)
        ]
    )
    retained = samples[cam._z(samples) >= cam.near]
    outline = frustum_outline(cam, a, b, 0.5, r1, 0.05)
    polygon = shapely.Polygon(outline[convex_hull(outline)])
    assert shapely.distance(shapely.points(cam.project(retained)), polygon).max() <= 0.05


def test_tube_chunk_boundaries_do_not_draw_transverse_seams(cam):
    import re
    from xml.etree import ElementTree as ET

    import shapely

    pts = np.array([world(cam, x, 0, 3) for x in np.linspace(-1, 1, 13)])
    scene = Scene(cam)
    scene.sort_by_depth(0)
    scene.tube(0, pts, 0.1, chunk=2, id="wire", fill="red", stroke="black")
    root = ET.fromstring(scene.to_svg_document())
    screen = cam.project(pts)
    core = shapely.box(screen[0, 0] + 20, -1, screen[-1, 0] - 20, 1)

    def inspect(node, inherited_stroke="none"):
        stroke = node.get("stroke", inherited_stroke)
        if node.tag.endswith("}path") and stroke != "none":
            for run in re.findall(r"M([^M]+)", node.get("d", "")):
                values = np.fromstring(run.replace("L", " ").replace("Z", " "), sep=" ")
                points = values.reshape(-1, 2)
                if "Z" in run:
                    points = np.vstack([points, points[:1]])
                if len(points) >= 2:
                    assert shapely.LineString(points).intersection(core).length < 1e-6
        for child in node:
            inspect(child, stroke)

    inspect(root)


def test_hidden_line_fragments_keep_dash_phase(cam):
    from vecview.rendering.python._perspective_canvas import _PerspectiveCanvas

    canvas = _PerspectiveCanvas(cam)
    points = np.array([world(cam, -1, 0, 4), world(cam, 1, 0, 4)])
    line = canvas._line([points], {"stroke": "red", "stroke_dasharray": "7 3", "id": "line"}, {})
    screen = cam.project(points)
    midpoint = screen.mean(axis=0)
    visible = np.array([midpoint, screen[-1]])
    hidden = np.array([screen[0], midpoint])
    result = line.rebuild([visible], [hidden])
    assert result[0].elements[0].stroke_dashoffset == pytest.approx(50)
    assert result[1].elements[0].stroke_dashoffset == pytest.approx(0)
    assert result[0].id == "line" and result[1].id == "line-hidden"


def test_sphere_visible_only_as_near_plane_cap():
    from xml.etree import ElementTree as ET

    cam = PerspectiveCamera(0, 0, 10, distance=10, near=0.1)
    scene = Scene(cam, pad=0)
    scene.sphere(0, (9.92, 0, 0), 0.05, id="ball", stroke="black", stroke_linecap="round")
    # At z=0.08 the tangent circle is clipped; only the z=0.1 cross-section survives.
    r = cam._focal / cam.near * math.sqrt(0.05**2 - 0.02**2)
    lo, hi = scene.bbox()
    np.testing.assert_allclose(lo, [-r, -r])
    np.testing.assert_allclose(hi, [r, r])
    root = ET.fromstring(scene.to_svg_document())
    (ball,) = root.findall(".//*[@id='ball']")
    assert len(ball) == 1 and ball[0].get("stroke") == "none"


@pytest.mark.parametrize("azim,elev", [(0, 0), (31, 26)])
def test_distant_sphere_keeps_radius_and_depth(azim, elev):
    from xml.etree import ElementTree as ET

    cam = PerspectiveCamera(azim, elev, 10, distance=1e8, origin=(3, -2, 1))
    center = cam.origin + 2 * cam.right
    scene = Scene(cam, pad=0)
    scene.sphere(0, center, 1, id="ball")
    root = ET.fromstring(scene.to_svg_document())
    (ball,) = root.findall(".//*[@id='ball']")
    assert ball.tag.endswith("}circle") and float(ball.attrib["r"]) == 10
    assert float(ball.attrib["cx"]) == 20
    hits = sphere_hits(cam, center, 1, np.array([[20, 0], [25, 0], [35, 0]]))
    np.testing.assert_allclose(cam.distance - hits[:2], [1, math.sqrt(0.75)], atol=1e-7)
    assert np.isinf(hits[2])


@pytest.mark.parametrize("fill_rule", ["evenodd", "nonzero"])
def test_near_clipped_stroked_polygon_keeps_styles_and_original_edges(fill_rule):
    from xml.etree import ElementTree as ET

    cam = PerspectiveCamera(0, 0, 10, distance=10, near=0.5)
    scene = Scene(cam)
    scene.polygon(
        0,
        [(9, -1, -1), (10, 1, -1), (10, 1, 1), (9, -1, 1)],
        id="sheet",
        fill="blue",
        fill_rule=fill_rule,
        stroke="black",
        stroke_linejoin="round",
        stroke_linecap="square",
        stroke_dasharray="4 2",
        opacity=0.5,
    )
    root = ET.fromstring(scene.to_svg_document())
    (sheet,) = root.findall(".//*[@id='sheet']")
    assert sheet.get("opacity") == "0.5" and sheet.get("fill-rule") == fill_rule
    fill, edge = sheet
    assert sheet.get("fill") == "blue" and fill.get("stroke") == "none"
    assert fill.attrib["d"].rstrip().endswith("Z") and edge.get("fill") == "none"
    assert edge.get("stroke") == "black" and edge.get("stroke-linejoin") == "round"
    assert edge.get("stroke-linecap") == "square" and edge.get("stroke-dasharray") == "4 2"
    # The three original sides form one open stroke. The cut closes only the fill.
    assert edge.attrib["d"].count("M") == 1 and edge.attrib["d"].count("L") == 3
    assert "Z" not in edge.attrib["d"]
