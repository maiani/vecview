"""Scenes: world-space objects in, one SVG document per camera out.

A :class:`Scene` only records what was drawn, the way a 3D application keeps
objects separate from the camera that views them.  Rendering replays the record
against a camera on a private canvas, which is where every projection happens.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

import svg

from vecview._drawing import AnimatedText, _trackable
from vecview._elements import DEFAULT_FONT, DEFAULT_TEXT_FILL, Align, TextContent, document_text
from vecview._solid_drawing import Part, _SolidDrawing
from vecview._tracks import Animated, Track
from vecview._types import Array, Style
from vecview.camera import Camera
from vecview.rendering import DrawCall, Projection, RenderEngine

type CameraRef = Camera | str
"""A camera, or the name of one in :attr:`Scene.cameras`."""


class Scene(_SolidDrawing):
    """A 3D scene: objects in world space, and the cameras that view them.

    Drawing calls record objects and nothing more; nothing is projected until
    the scene is rendered.  As in a 3D application, a scene can hold any number
    of named cameras, one of them active, and a render uses the active camera
    unless told which other to use::

        scene = Scene(pad=28, background="#ffffff")
        scene.sphere(10, (0, 0, 0), 1.0, fill="#c33")
        scene.cameras["main"] = OrthographicCamera(35, 24, 62)
        scene.cameras["cabinet"] = ObliqueCamera.cabinet(62)
        scene.camera = "main"  # the active camera
        scene.save("main.svg")
        scene.save("cabinet.svg", "cabinet")
        scene.render(OrthographicCamera.isometric(62))  # any camera, named or not

    :attr:`camera` is the active camera, which :meth:`render`, :meth:`save`,
    and :meth:`bbox` use unless given another, and which
    :meth:`to_svg_document` -- the zero-argument embedding contract -- always
    uses.  Set it to the name of a camera in :attr:`cameras`, which keeps
    following that entry if it is replaced, or to a camera directly.  It may be
    ``None`` while the scene is built.  It may also be a :class:`Track` of
    cameras, for a view that moves: :meth:`at` reads it at each time, and
    :attr:`camera` is the camera at ``t = 0``.

    Draw order is an explicit integer ``layer`` per call, resolved stably by
    insertion order within a layer.  There is no z-buffer, and no layer is
    depth-sorted unless it asks to be with :meth:`sort_by_depth`: for a schematic
    with a beam passing through a translucent slab, deciding what occludes what
    by hand is worth more than getting it automatically and almost right, while
    for a lattice of hundreds of atoms deciding visibility by depth is the only
    practical answer.  :meth:`Camera.visible` handles the one case where the
    answer is unambiguous -- the back faces of a convex solid.

    Every drawing call that takes style keywords also takes ``class_``: one
    string, space-separated as in SVG, or a sequence of names.  An ``id`` names
    one object; a class names a kind of object -- ``class_="gate"`` on all four
    gates -- so a stylesheet, a selector, or Inkscape can reach them together.
    Each top-level element a call emits carries the classes: every face of
    :meth:`faces`, both strokes of :meth:`edges`, every piece of a sliced or
    chunked solid, and both parts of a line a depth-sorted layer splits.  The
    elements inside a solid's ``<g>`` do not repeat them, so a selector
    matches each object once.

    Args:
        camera: The active camera, or the name of one in ``cameras``, a track of
            either, or ``None`` to choose one later.
        cameras: Named cameras the scene holds.
        pad: Default margin added around the fitted content.
        background: Default background fill, or ``None`` for a transparent document.
        engine: The engine used for bounds, stills, and animation frames. Defaults to PythonEngine.
        tolerance: Perspective curve approximation in SVG units, default 0.1.
            Must exceed 0.01; parallel renderers do not use it.
    """

    def __init__(
        self,
        camera: CameraRef | Track[CameraRef] | None = None,
        *,
        cameras: Mapping[str, Camera] | None = None,
        pad: float = 26.0,
        background: str | None = None,
        tolerance: float = 0.1,
        engine: RenderEngine | None = None,
    ) -> None:
        super().__init__()
        self.cameras: dict[str, Camera] = dict(cameras or {})
        self._active: CameraRef | Track[CameraRef] | None = None
        self.camera = camera
        self.pad = float(pad)
        self.background = background
        if engine is None:
            from vecview.rendering.python import PythonEngine

            engine = PythonEngine()
        self.engine: RenderEngine = engine
        if not math.isfinite(tolerance) or tolerance <= 0.01:
            raise ValueError("tolerance must be finite and greater than 0.01 SVG units")
        self.tolerance = float(tolerance)

    def __repr__(self) -> str:
        names = ", ".join(self.cameras)
        return f"Scene({self._active!r}, cameras=[{names}], {len(self._log)} calls)"

    # --- cameras ----------------------------------------------------------
    @property
    def camera(self) -> Camera | None:
        """The active camera, looked up by name if it was set by name, at ``t = 0`` if a track."""
        active = self._active(0.0) if isinstance(self._active, Track) else self._active
        return None if active is None else self._lookup(active)

    @camera.setter
    def camera(self, value: CameraRef | Track[CameraRef] | None) -> None:
        first = value(0.0) if isinstance(value, Track) else value
        if isinstance(first, str):
            self._lookup(first)
        elif first is not None and not isinstance(first, Camera):
            raise TypeError(f"a camera must be a Camera or a camera's name, got {first!r}")
        self._active = value

    def _lookup(self, ref: CameraRef) -> Camera:
        if not isinstance(ref, str):
            return ref
        if ref not in self.cameras:
            raise KeyError(f"no camera named {ref!r}; the scene has {sorted(self.cameras)}")
        return self.cameras[ref]

    def _view(self, camera: CameraRef | None) -> Camera:
        if camera is not None:
            return self._lookup(camera)
        active = self.camera
        if active is None:
            raise ValueError("no camera to render with: pass one, or set scene.camera")
        return active

    # --- rendering --------------------------------------------------------
    @property
    def _animated(self) -> bool:
        return isinstance(self._active, Track) or super()._animated

    def _blank(self, t: float = 0.0) -> Scene:
        active = self._active(t) if isinstance(self._active, Track) else self._active
        return Scene(
            active,
            cameras=self.cameras,
            pad=self.pad,
            background=self.background,
            tolerance=self.tolerance,
            engine=self.engine,
        )

    def _still(self) -> list[DrawCall]:
        """The calls to render: a scene with tracks is drawn as it stands at ``t = 0``."""
        return (self.at(0.0) if self._animated else self)._calls()

    def _project(self, camera: CameraRef | None) -> Projection:
        return self.engine.project(self._view(camera), self._still(), tolerance=self.tolerance)

    @property
    def is_empty(self) -> bool:
        """Whether nothing has been drawn that a viewBox could be fitted to.

        Settings and definitions do not count, and neither do the calls that
        never grow the box: :meth:`add`, and :meth:`rect2d` or :meth:`text2d`
        with ``grow=False``.  So a scene is empty exactly when rendering it
        would raise for want of content.
        """
        return not any(call.grows_bounds for call in self._still())

    def bbox(self, camera: CameraRef | None = None) -> tuple[Array, Array]:
        """Screen-space bounds of the content under ``camera`` (default: the active one).

        Text extents are estimated from a nominal glyph width, which is enough
        to keep the fitted viewBox from clipping a label but is not exact.
        """
        return self._project(camera).bbox()

    def render(
        self,
        camera: CameraRef | None = None,
        *,
        pad: float | None = None,
        background: str | None = None,
    ) -> svg.SVG:
        """Project the scene and assemble the document, fitting the viewBox to the content.

        Nothing has to be centred by hand: the viewBox follows the geometry.
        Rendering is a pure function of the recorded calls and the camera, so
        it can be called any number of times, with any cameras.

        Args:
            camera: A camera, or the name of one in :attr:`cameras`; defaults
                to the active :attr:`camera`.
            pad: Margin around the content; defaults to the scene's ``pad``.
            background: Background fill; defaults to the scene's ``background``.

        Raises:
            ValueError: If there is no camera, or nothing to fit a viewBox to.
            KeyError: For a camera name the scene does not hold.
        """
        projection = self._project(camera)
        lo, hi = projection.bbox()
        if not all(map(math.isfinite, lo)):
            raise ValueError("cannot render an empty scene: no geometry to fit a viewBox to")
        margin = self.pad if pad is None else float(pad)
        lo, hi = lo - margin, hi + margin
        # Round once so the background exactly covers the viewBox.
        x, y, w, h = (round(float(v), 1) for v in (*lo, *(hi - lo)))
        drawing = projection.drawing()
        elements: list[svg.Element] = (
            [svg.Defs(elements=list(drawing.defs))] if drawing.defs else []
        )
        fill = self.background if background is None else background
        if fill:
            elements.append(svg.Rect(x=x, y=y, width=w, height=h, fill=fill))
        elements.extend(element for _, element in drawing.layers)
        return svg.SVG(width=w, height=h, viewBox=svg.ViewBoxSpec(x, y, w, h), elements=elements)

    def with_camera(self, camera: CameraRef) -> Scene:
        """A copy of this scene whose active camera is ``camera``.

        The recorded calls and the named cameras are copied, so later changes to
        either scene do not affect the other.  Useful for handing the same
        scene, seen two ways, to a tool that only calls :meth:`to_svg_document`.

        Two things behave as their names promise rather than as a new camera
        might suggest.  Screen-space calls -- :meth:`rect2d`, :meth:`text2d`,
        and anything handed to :meth:`add` -- stay at the same screen
        coordinates, because that is what "screen space" means.  And geometry
        computed by the *caller* from a camera (a point placed via
        :meth:`Camera.at`, say) is baked in already.

        The world-space arrays handed to :meth:`polygon` and friends are held by
        reference, not copied, so do not mutate them after adding.
        """
        clone = Scene(
            camera,
            cameras=self.cameras,
            pad=self.pad,
            background=self.background,
            tolerance=self.tolerance,
            engine=self.engine,
        )
        clone._log = list(self._log)
        return clone

    def _repr_svg_(self) -> str | None:
        """Show the scene inline in Jupyter; ``None`` (plain repr) without a camera or content."""
        if self.camera is None or self.is_empty:
            return None
        return self.to_svg_document()

    def _cache_key(self, camera_ref: CameraRef | None = None) -> bytes | None:
        """A content key for this static SVG, or None when a fresh render is needed.

        Covers the active camera, page settings, recorded operations and renderer
        versions. An svg.py element given to :meth:`add`, :meth:`add_def` or
        ``slot`` counts by its markup, which is what the document holds. Tracks,
        custom engines or cameras, and inputs of any other type require a fresh
        render.
        """
        from vecview._scene_key import scene_key
        from vecview.projections import ObliqueCamera, OrthographicCamera, PerspectiveCamera
        from vecview.rendering.python import PythonEngine

        if (
            type(self) is not Scene
            or type(self.engine) is not PythonEngine
            or vars(self.engine)
            or self._animated
        ):
            return None
        camera = self._view(camera_ref)
        if type(camera) not in (OrthographicCamera, ObliqueCamera, PerspectiveCamera):
            return None
        return scene_key(
            type(camera).__name__,
            vars(camera),
            self.pad,
            self.background,
            self.tolerance,
            self._calls(),
        )

    def to_svg_document(self) -> str:
        """Return the scene, seen by its active :attr:`camera`, as a complete SVG document.

        This is the whole surface a consumer needs.  A tool that assembles a
        larger document can accept any object exposing this method and place a
        scene without importing this package, or being imported by it.  The
        document credits VecView in a Dublin Core ``<metadata>`` block, which
        :meth:`render` leaves out of the drawing it returns.
        """
        return self._document(None)

    def _document(self, camera: CameraRef | None) -> str:
        from vecview._cache_policy import settings
        from vecview._svg_cache import document

        mode, root = settings()
        if root is not None:
            try:
                key = self._cache_key(camera)
            except OSError:
                key = None
            if key is not None:
                return document(root, mode, key, lambda: document_text(self.render(camera)))
        return document_text(self.render(camera))

    def save(self, path: str | Path, camera: CameraRef | None = None) -> Path:
        """Write the document rendered by ``camera`` (default: the active one); return the path.

        Only SVG is written.  Rasterizing and PDF are left to the consumer,
        which is what keeps them out of this package's dependencies -- run
        ``cairosvg`` over the file, or hand :meth:`to_svg_document` to whatever
        assembles the final page.
        """
        out = Path(path)
        out.write_text(self._document(camera), encoding="utf-8")
        return out

    # --- drawing ----------------------------------------------------------
    def sort_by_depth(self, layer: int) -> None:
        """Decide what hides what in ``layer`` by depth, instead of by draw order.

        Visibility is decided point by point.  Each surface keeps its native
        element, clipped to the part of it that no opaque surface hides --
        found exactly between two planar surfaces, and elsewhere traced on a
        grid of half a screen unit, at most 160 steps across an overlap -- so a
        bond can run into an atom's centre, two planes can cross, and a coil
        can wrap its core.  Each line is cut where an opaque surface hides it;
        the hidden part is dropped, or drawn in the ``back`` style of
        :meth:`polyline`, :meth:`edges`, or :meth:`sphere_curve`.  Translucent
        surfaces hide nothing but are clipped by what is in front of them, and
        are painted back to front over the opaque ones.  Screen-space elements
        go on top in insertion order.  Other layers are untouched.

        An unstroked flat polygon is redrawn as just its visible part, one
        ``<path>`` with the same id, classes, and style, instead of clipped.  A
        surface whose fill shows whole keeps its whole stroke, even where the
        stroke's overhang runs under a nearer surface -- along the seams of a
        stroked mesh -- so it is not clipped either.

        It costs more than drawing in order -- up to a few seconds for a layer
        of hundreds of solids -- and adds one ``<clipPath>`` per other partly
        hidden element.

        A beam inside a translucent slab still belongs on separate layers: a
        translucent face hides nothing, so no rule of visibility orders it.

        The setting is recorded, so rendering with another camera re-sorts.
        """
        self._add("sort_by_depth", layer)

    @_trackable
    def add(self, layer: Animated[int], element: Animated[svg.Element]) -> None:
        """Add a ready-made ``svg.py`` element at ``layer``, bypassing projection."""
        self._add("add", layer, element)

    @_trackable
    def add_def(self, element: Animated[svg.Element]) -> None:
        """Add an element to ``<defs>`` -- a gradient, marker, or clip path."""
        self._add("add_def", element)

    @_trackable
    def rect2d(
        self,
        layer: Animated[int],
        x: Animated[float],
        y: Animated[float],
        w: Animated[float],
        h: Animated[float],
        grow: Animated[bool] = False,
        **style: Style,
    ) -> None:
        """Rectangle in screen coordinates -- a backdrop, glow, or gradient wash.

        Excluded from the bounding box by default, so a soft glow extending past
        the geometry does not inflate the fitted viewBox.
        """
        self._add("rect2d", layer, x, y, w, h, grow, **style)

    @_trackable
    def text2d(
        self,
        layer: Animated[int],
        x: Animated[float],
        y: Animated[float],
        s: AnimatedText,
        size: Animated[float] = 22.0,
        grow: Animated[bool] = True,
        **style: Style,
    ) -> None:
        """Text in screen coordinates; ``s`` as for :meth:`text`."""
        style.setdefault("font_family", DEFAULT_FONT)
        style.setdefault("fill", DEFAULT_TEXT_FILL)
        self._add("text2d", layer, x, y, s, size, grow, **style)


__all__ = [
    "DEFAULT_FONT",
    "DEFAULT_TEXT_FILL",
    "Align",
    "CameraRef",
    "Part",
    "Scene",
    "TextContent",
]
