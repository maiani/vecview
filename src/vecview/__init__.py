"""Layered 3D scenes that render to SVG.

A small projection layer on top of `svg.py <https://pypi.org/project/svg.py/>`_.
``svg.py`` builds the elements; this package supplies what it has no notion of --
a camera, world-space glyph geometry, and an explicit layer stack.

World coordinates are right-handed ``(x, y, z)`` with ``z`` up.  Parallel edges stay parallel under
:class:`OrthographicCamera` (isometric, dimetric, trimetric) and
:class:`ObliqueCamera` (cavalier and cabinet). :class:`PerspectiveCamera`
gives objects a position-dependent scale. All three use the same scene API::

    import vecview

    cam = vecview.OrthographicCamera(azim_deg=35, elev_deg=24, scale=62)
    scene = vecview.Scene(cam, pad=28, background="#ffffff")

    slab = vecview.box_faces(center=(0, 0, -0.45), size=(11, 9, 0.9))
    scene.faces(10, slab, cull=True, fill="#cfd6e0", stroke="#8b96a6")
    scene.save("slab.svg")

The rendered document is also available as a string from
:meth:`Scene.to_svg_document`, for handing to a tool that assembles a larger
document.
"""

from __future__ import annotations

from vecview import animation as animation
from vecview import outlines as outlines
from vecview import rendering as rendering
from vecview._cache_policy import render_cache
from vecview._types import Region
from vecview._vec import unit
from vecview.animation import Animation
from vecview.camera import Camera, ParallelCamera
from vecview.projections import (
    ISOMETRIC_ELEV_DEG,
    ISOMETRIC_RATIO,
    ObliqueCamera,
    OrthographicCamera,
    PerspectiveCamera,
)
from vecview.scene import Part, Scene
from vecview.shapes import (
    Face,
    annulus,
    annulus_sector,
    arc_shape,
    arrow_shape,
    box_faces,
    circle_shape,
    convex_polyhedron,
    cut,
    double_arrow_shape,
    ellipse_shape,
    extrude,
    helix,
    in_plane_dir,
    path_arrow_shape,
    prism_faces,
    rect_shape,
    revolve,
    sine_ribbon,
    surface_faces,
    trim_corners,
)

__version__ = "0.6.0"

__all__ = [
    "ISOMETRIC_ELEV_DEG",
    "ISOMETRIC_RATIO",
    "Animation",
    "Camera",
    "Face",
    "ObliqueCamera",
    "OrthographicCamera",
    "ParallelCamera",
    "Part",
    "PerspectiveCamera",
    "Region",
    "Scene",
    "__version__",
    "animation",
    "annulus",
    "annulus_sector",
    "arc_shape",
    "arrow_shape",
    "box_faces",
    "circle_shape",
    "convex_polyhedron",
    "cut",
    "double_arrow_shape",
    "ellipse_shape",
    "extrude",
    "helix",
    "in_plane_dir",
    "path_arrow_shape",
    "prism_faces",
    "rect_shape",
    "render_cache",
    "rendering",
    "revolve",
    "sine_ribbon",
    "surface_faces",
    "trim_corners",
    "unit",
]
