"""The canvas a scene is replayed onto: one camera, the layer stack, and exact visibility.

It draws everything but the curved solids, which :mod:`vecview._solids` adds.
"""

from __future__ import annotations

import dataclasses
import functools
import heapq
import itertools
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Literal, cast

import numpy as np
import svg

from vecview._elements import (
    _ALIGN,
    DEFAULT_FONT,
    DEFAULT_TEXT_FILL,
    Align,
    TextContent,
    _check_unique_ids,
    _face_id,
    _num,
    _path,
    _points,
    _text_content,
    _text_length,
)
from vecview._line_art import feature_lines
from vecview._occlusion import (
    Line,
    Piece,
    Shape,
    Surface,
    Visibility,
    planar_depth,
    plane_through,
)
from vecview._place import _Frame
from vecview._types import Array, Point3, Points3, Shape2, Shape3, Style
from vecview._vec import as_points, as_rings, basis_for, convex_hull, cut_polyline, distinct, unit
from vecview.camera import Camera, ParallelCamera
from vecview.shapes import Face, Pivot, arrow_shape, prism_faces


def _runs(visible: list[bool]) -> list[tuple[int, int]]:
    """Maximal runs of consecutive ``True`` entries in a cyclic sequence.

    Each run is ``(start, count)``; a run may wrap past the end.  A sequence
    that is ``True`` throughout is one run starting at ``0``.
    """
    n = len(visible)
    if all(visible):
        return [(0, n)] if n else []
    # Start scanning just after a False entry, so no run is split by the wrap.
    first = next(i for i in range(n) if not visible[i]) + 1
    runs: list[tuple[int, int]] = []
    count = 0
    for k in range(n):
        i = (first + k) % n
        if visible[i]:
            count += 1
        elif count:
            runs.append(((i - count) % n, count))
            count = 0
    if count:
        runs.append(((first + n - count) % n, count))
    return runs


def _parallel(cam: Camera, what: str) -> ParallelCamera:
    """``cam`` as a :class:`ParallelCamera`, or a clear error naming ``what`` needs it."""
    if not isinstance(cam, ParallelCamera):
        raise TypeError(
            f"{type(cam).__name__} cannot {what}: it needs the affine map only a "
            "parallel projection has"
        )
    return cam


def _spanning_corners(faces: Sequence[Face]) -> Array:
    """Three widely spanning corners per face, including collapsed cone quads."""
    groups: dict[int, list[int]] = {}
    for i, face in enumerate(faces):
        groups.setdefault(len(face.points), []).append(i)
    corners = np.empty((len(faces), 3, 3))
    for indices in groups.values():
        points = np.stack([faces[i].points for i in indices])
        corners[indices] = _span_batch(points)
    return corners


def _span_batch(points: Array) -> Array:
    """Three spanning corners for each ring in a batch of equal-size faces."""
    first = points[:, 0]
    second = np.where(np.any(points[:, 1] != first, axis=1)[:, None], points[:, 1], points[:, 2])
    edges = points - first[:, None]
    area = np.linalg.norm(np.cross((second - first)[:, None], edges), axis=2)
    third = points[np.arange(len(points)), area.argmax(axis=1)]
    return np.stack((first, second, third), axis=1)


def _coverage(style: Mapping[str, Style]) -> tuple[bool, float]:
    """Whether a style hides what is behind it, and half its stroke width."""

    def amount(key: str) -> float:
        value = style.get(key, 1.0)
        return float(value) if isinstance(value, int | float) else 1.0

    opaque = style.get("fill") != "none" and amount("opacity") >= 1 and amount("fill_opacity") >= 1
    stroked = style.get("stroke") not in (None, "none")
    return opaque, 0.5 * amount("stroke_width") if stroked else 0.0


def _visible_part(element: svg.Polygon | svg.Path, rings: list[Array]) -> svg.Path:
    """An unstroked polygon redrawn as just its visible region: one ``<path>``.

    The same pixels as clipping the polygon to ``rings``, without the clip path
    or the hidden geometry; the id, classes, and style carry over.
    """
    attrs = {
        f.name: getattr(element, f.name)
        for f in dataclasses.fields(element)
        if f.name not in ("points", "d") and getattr(element, f.name) is not None
    }
    if len(rings) > 1:
        attrs["fill_rule"] = "evenodd"
    return svg.Path(d=_path(rings, closed=True), **attrs)


class _Canvas:
    """One projection of a scene: its recorded calls replayed against a camera.

    Every method with a public name implements the :class:`Scene` method of the
    same name, which documents it.  A canvas is built, filled, and turned into a
    document by :meth:`Scene.render`, and never escapes it.
    """

    def __init__(self, cam: Camera) -> None:
        self.cam = cam
        self.items: list[tuple[int, int, svg.Element]] = []
        self.defs: list[svg.Element] = []
        self._seq = 0
        self._lo: Array = np.array([np.inf, np.inf])
        self._hi: Array = np.array([-np.inf, -np.inf])
        self._depths: dict[int, float] = {}
        self._sorted: set[int] = set()
        self._resolved = False  # whether the sorted layers have been occluded
        self._shapes: dict[int, Callable[[], Shape | None]] = {}
        self._opaque: set[int] = set()
        self._rank: dict[int, int] = {}
        self._shared: set[str] = set()
        # The classes of the call being replayed, which every element it emits carries.
        self.classes: tuple[str, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not bool(np.all(np.isfinite(self._lo)))

    def bbox(self) -> tuple[Array, Array]:
        return self._lo.copy(), self._hi.copy()

    def document(self, pad: float, background: str | None) -> svg.SVG:
        """Assemble the document, fitting the viewBox to the content plus ``pad``."""
        if self.is_empty:
            raise ValueError("cannot render an empty scene: no geometry to fit a viewBox to")
        lo, hi = self._lo - pad, self._hi + pad
        # One rounding for the viewBox and the background, so the one covers the other.
        x, y, w, h = (round(float(v), 1) for v in (*lo, *(hi - lo)))
        elements = self._elements()
        if background:
            elements.insert(
                1 if self.defs else 0, svg.Rect(x=x, y=y, width=w, height=h, fill=background)
            )
        return svg.SVG(width=w, height=h, viewBox=svg.ViewBoxSpec(x, y, w, h), elements=elements)

    def _elements(self) -> list[svg.Element]:
        """Assemble projected elements without fitting a viewport or adding a background."""
        drawn = [el for _, el in self._layered()]  # occluding first adds clip paths to defs
        elements: list[svg.Element] = [svg.Defs(elements=list(self.defs))] if self.defs else []
        elements += drawn
        _check_unique_ids(elements)
        return elements

    def _layered(self) -> list[tuple[int, svg.Element]]:
        """Every projected element with its layer, in paint order, the sorted layers occluded."""
        if self._sorted and not self._resolved:
            self._occlude()
            self._resolved = True
        return [(layer, el) for layer, _, el in sorted(self.items, key=self._order)]

    def _grow(self, pts2: np.ndarray) -> None:
        p = np.atleast_2d(pts2)
        self._lo = np.minimum(self._lo, p.min(axis=0))
        self._hi = np.maximum(self._hi, p.max(axis=0))

    def _emit(self, layer: int, element: svg.Element, depth: float | None = None) -> None:
        """Queue an element at ``layer`` without logging it.

        ``depth`` is what a layer passed to :meth:`sort_by_depth` orders by.  It
        is rounded so that equal depths tie exactly and fall back to insertion
        order, rather than to the last bits of a floating-point sum.
        """
        if depth is not None:
            self._depths[self._seq] = _num(depth, 6)
        if self.classes:
            element.class_ = list(self.classes)  # ty: ignore[unresolved-attribute]
        self.items.append((int(layer), self._seq, element))
        self._seq += 1

    def _depth(self, pts3: Points3) -> float:
        """Mean depth of world points: the key one element sorts by."""
        return float(np.mean(self.cam.depth(pts3)))

    def sort_by_depth(self, layer: int) -> None:
        """Decide visibility in ``layer`` by depth instead of by insertion."""
        self._sorted.add(int(layer))

    # --- occlusion --------------------------------------------------------
    def _shape(self, build: Callable[[], Shape | None]) -> None:
        """Describe the element just emitted, for a sorted layer to resolve.

        Kept as a thunk: only the layers sorted by depth pay for building the
        shapes.
        """
        self._shapes[self._seq - 1] = build

    def _planar_piece(self, pts3: Points3) -> Piece | None:
        pts = as_points(pts3)
        screen = self.cam.project(pts)
        plane = plane_through(screen, self.cam.depth(pts))
        return None if plane is None else Piece(screen, planar_depth(plane), plane)

    def _convex_piece(self, faces: Sequence[Face]) -> Piece | None:
        """A convex solid: depth is the nearest of its front faces' planes."""
        points = np.vstack([face.points for face in faces])
        return self._convex_planes(
            points, _spanning_corners(faces), [face.normal for face in faces]
        )

    def _convex_planes(self, points: Array, corners: Array, normals: Points3) -> Piece | None:
        """Check face eligibility now and solve the surviving planes on first depth query."""
        cam = _parallel(self.cam, "resolve occlusion")
        flat = corners.reshape(-1, 3)
        screen = cam.project(flat).reshape(-1, 3, 2)
        matrices = np.concatenate((screen, np.ones((*screen.shape[:2], 1))), axis=2)
        scale = max(float(np.abs(screen).max()), 1.0)
        valid = np.abs(np.linalg.det(matrices)) > 1e-9 * scale**2
        facing = cam._facing_mask(np.asarray(normals, dtype=float)[valid])
        if not facing.any():
            return None
        projected = cam.project(points)
        outline = projected[convex_hull(projected)]
        size = float(np.ptp(projected, axis=0).max()) or 1.0

        @functools.cache
        def planes() -> tuple[Array, Array]:
            heights = cam.depth(flat).reshape(-1, 3, 1)
            coefficients = np.linalg.solve(matrices[valid], heights[valid])[..., 0]
            return coefficients[facing], coefficients[~facing]

        def depth(xy: Array) -> Array:
            near, _ = planes()
            return (xy @ near[:, :2].T + near[:, 2]).min(axis=1)

        def covers(xy: Array) -> Any:
            _, far = planes()
            exit_ = (xy @ far[:, :2].T + far[:, 2]).max(axis=1)
            return depth(xy) >= exit_ - 1e-9 * size

        return Piece(outline, depth, None, None if facing.all() else covers)

    def _grown(self, pad: float) -> float:
        """A stroke's half-width in world units, by which a solid's depth is grown.

        Depth is then defined, and the solid in front, over the whole of its
        drawn outline; otherwise whatever is behind would claim the stroke.
        """
        return pad / self.cam.scale

    def _line(
        self,
        runs3: Sequence[Array],
        style: Mapping[str, Style],
        back: Mapping[str, Style] | None,
    ) -> Line:
        """A stroked shape: its runs with depths, and how to redraw it once split."""
        runs = [(self.cam.project(run), self.cam.depth(run)) for run in runs3]
        base = style.get("id")

        def rebuild(visible: list[Array], hidden: list[Array]) -> list[svg.Element]:
            out: list[svg.Element] = []
            if visible:
                out.append(svg.Path(d=_path(visible), **style))
            if hidden and back is not None:
                attrs: dict[str, Style] = {**style, **back}
                if base is not None:
                    attrs["id"] = f"{base}-hidden"
                out.append(svg.Path(d=_path(hidden), **attrs))
            return out

        return Line(runs, rebuild)

    def _paint_order(
        self, members: Sequence[tuple[int, Shape]], seen: Sequence[Visibility]
    ) -> None:
        """Order a sorted layer's opaque surfaces so whatever hides another comes after it.

        Clipped, opaque surfaces overlap only along their edges, and there the
        one in front must be painted last.  A topological sort of "hides part
        of" gives that order; depth breaks ties, and a cycle -- planes that
        cross -- falls back to depth for the surfaces caught in it.
        """
        seqs = [seq for seq, _ in members]
        after: dict[int, set[int]] = {seq: set() for seq in seqs}
        for (seq, _), visibility in zip(members, seen, strict=True):
            for other in visibility.hidden_by:
                after[seq].add(seqs[other])
        waiting = {seq: 0 for seq in seqs}
        for seq in seqs:
            for later in after[seq]:
                waiting[later] += 1

        def key(seq: int) -> tuple[float, int]:
            return (self._depths.get(seq, 0.0), seq)

        # The surface to paint next is the farthest ready one; keys are unique,
        # so a heap pops in exactly the order a sorted list would.
        ready = [(key(seq), seq) for seq in seqs if waiting[seq] == 0]
        heapq.heapify(ready)
        left = set(seqs)
        rank = len(self._rank)
        while left:
            # A cycle leaves nothing ready: take the farthest surface caught in it.
            seq = heapq.heappop(ready)[1] if ready else min(left, key=key)
            if seq not in left:
                continue
            left.discard(seq)
            self._rank[seq] = rank
            rank += 1
            for later in after[seq]:
                waiting[later] -= 1
                if waiting[later] == 0 and later in left:
                    heapq.heappush(ready, (key(later), later))

    def _occlude(self) -> None:
        """Resolve every sorted layer: clip surfaces to what shows, split lines."""
        from vecview._occlusion import resolve

        outcome: dict[int, tuple[Shape, Visibility]] = {}
        for layer in sorted(self._sorted):
            seqs = [seq for at, seq, _ in self.items if at == layer and seq in self._shapes]
            built = [(seq, self._shapes[seq]()) for seq in seqs]
            members = [(seq, shape) for seq, shape in built if shape is not None]
            seen_all = resolve(
                [shape for _, shape in members],
                depth_scale=getattr(self, "_visibility_scale", None),
            )
            for (seq, shape), seen in zip(members, seen_all, strict=True):
                outcome[seq] = (shape, seen)
            self._paint_order(members, seen_all)
        items: list[tuple[int, int, svg.Element]] = []
        for layer, seq, element in self.items:
            if seq not in outcome:
                items.append((layer, seq, element))
                continue
            shape, seen = outcome[seq]
            if isinstance(shape, Surface):
                if shape.opaque:
                    self._opaque.add(seq)
                rings = seen.rings
                if rings is None or seen.whole_fill:
                    items.append((layer, seq, element))
                elif rings and seen.redraw and isinstance(element, svg.Polygon | svg.Path):
                    items.append((layer, seq, _visible_part(element, rings)))
                elif rings:
                    name = getattr(element, "id", None)
                    clip = f"{name}-visible" if name else f"visible-{seq}"
                    region = svg.Path(d=_path(rings, closed=True), clip_rule="evenodd")
                    self.defs.append(svg.ClipPath(id=clip, elements=[region]))
                    element.clip_path = f"url(#{clip})"  # ty: ignore[unresolved-attribute]
                    items.append((layer, seq, element))
            elif seen.hidden:
                rebuilt = shape.rebuild(seen.visible, seen.hidden)
                for part in rebuilt:
                    part.class_ = getattr(element, "class_", None)  # ty: ignore[unresolved-attribute]
                items += [(layer, seq, part) for part in rebuilt]
            else:
                items.append((layer, seq, element))
        self.items = items

    def add(self, layer: int, element: svg.Element) -> None:
        """Add a ready-made ``svg.py`` element at ``layer``, bypassing projection."""
        self._emit(layer, element)

    def add_def(self, element: svg.Element) -> None:
        """Add an element to ``<defs>`` -- a gradient, marker, or clip path."""
        self.defs.append(element)

    def polygon(self, layer: int, pts3: Shape3, **style: Style) -> None:
        """Filled polygon through projected world points, or a shape with holes."""
        rings = as_rings(pts3, 3)
        if len(rings) > 1:
            self._holed(layer, rings, **style)
            return
        (pts,) = rings
        p = self.cam.project(pts)
        self._grow(p)
        self._emit(layer, svg.Polygon(points=_points(p), **style), self._depth(pts))
        if style.get("fill") == "none":
            self._shape(lambda: self._line([np.vstack([pts, pts[:1]])], style, None))
        else:
            opaque, pad = _coverage(style)

            def surface() -> Surface | None:
                piece = self._planar_piece(pts)
                return None if piece is None else Surface([piece], opaque, pad, redraw=True)

            self._shape(surface)

    def _holed(self, layer: int, rings: list[Array], **style: Style) -> None:
        """A polygon with holes: one even-odd ``<path>`` through every ring."""
        projected = [self.cam.project(ring) for ring in rings]
        self._grow(projected[0])
        attrs: dict[str, Style] = {"fill_rule": "evenodd", **style}
        self._emit(layer, svg.Path(d=_path(projected, closed=True), **attrs), self._depth(rings[0]))
        if style.get("fill") == "none":
            closed = [np.vstack([ring, ring[:1]]) for ring in rings]
            self._shape(lambda: self._line(closed, style, None))
            return
        opaque, pad = _coverage(style)

        def surface() -> Surface | None:
            piece = self._planar_piece(rings[0])
            if piece is None:
                return None
            piece.holes = projected[1:]
            return Surface([piece], opaque, pad, redraw=True)

        self._shape(surface)

    def polyline(
        self, layer: int, pts3: Points3, *, back: Mapping[str, Style] | None = None, **style: Style
    ) -> None:
        """Open path through projected world points; unfilled unless asked."""
        style.setdefault("fill", "none")
        p = self.cam.project(pts3)
        self._grow(p)
        self._emit(layer, svg.Polyline(points=_points(p), **style), self._depth(pts3))
        pts = as_points(pts3)
        self._shape(lambda: self._line([pts], style, back))

    def faces(
        self, layer: int, faces: Iterable[Face], *, cull: bool = False, **style: Style
    ) -> None:
        """Draw each face as a polygon, all with the same style."""
        base = style.pop("id", None)
        given = list(faces)
        drawn = self.cam.visible(given) if cull else given
        for face in drawn:
            shape = face.region if face.holes else face.points
            if base is None:
                self.polygon(layer, shape, **style)
            else:
                self.polygon(layer, shape, id=_face_id(str(base), face.name), **style)

    def plane(
        self,
        layer: int,
        origin: Point3,
        u_edge: Point3,
        v_edge: Point3,
        *,
        id: str,
        **style: Style,
    ) -> None:
        """Reserve an empty group occupying a rectangle of a world plane."""
        cam = _parallel(self.cam, "embed content in a plane")
        matrix = cam.plane_matrix(origin, u_edge, v_edge)
        o = np.asarray(origin, dtype=np.float64)
        u = np.asarray(u_edge, dtype=np.float64)
        v = np.asarray(v_edge, dtype=np.float64)
        self._grow(self.cam.project([o, o + u, o + u + v, o + v]))
        self._emit(
            layer,
            svg.G(
                id=id,
                transform=[svg.Matrix(*(round(value, 4) for value in matrix))],
                **style,
            ),
            self._depth([o + (u + v) / 2.0]),
        )

    def slot(
        self,
        layer: int,
        pt3: Point3,
        w: float,
        h: float,
        *,
        id: str,
        align: Align = "center",
        dx: float = 0.0,
        dy: float = 0.0,
        content: svg.Element | None = None,
        **style: Style,
    ) -> None:
        """A screen-aligned group anchored at a projected world point, holding ``content``."""
        if align not in _ALIGN:
            raise ValueError(f"unknown align {align!r}; expected one of {sorted(_ALIGN)}")
        x, y = self.cam.at(pt3)
        x, y = x + dx, y + dy
        fx, fy = _ALIGN[align]
        x0, y0 = x - fx * w, y - fy * h
        self._grow(np.array([[x0, y0], [x0 + w, y0 + h]]))
        # The content's top-left goes to the box's, as a consumer would place it.
        corner: list[svg.Transform] = [svg.Translate(round(-fx * w, 2), round(-fy * h, 2))]
        held: list[svg.Element] | None = None
        if content is not None:
            held = [svg.G(transform=corner, elements=[content])]
        self._emit(
            layer,
            svg.G(
                id=id,
                transform=[svg.Translate(round(x, 2), round(y, 2))],
                data={"align": align},
                elements=held,
                **style,
            ),
            self._depth([pt3]),
        )

    def silhouette(self, layer: int, solid: Iterable[Face] | Points3, **style: Style) -> None:
        """Fill the projected outline of a convex solid as one polygon."""
        given = list(solid)
        if given and isinstance(given[0], Face):
            pts = np.vstack([face.points for face in given if isinstance(face, Face)])
        else:
            pts = as_points(cast(Points3, given))
        p = self.cam.project(pts)
        outline = p[convex_hull(p)]
        self._grow(outline)
        self._emit(layer, svg.Polygon(points=_points(outline), **style), self._depth(pts))
        solid = [face for face in given if isinstance(face, Face)]
        if solid:
            opaque, pad = _coverage(style)

            def surface() -> Surface | None:
                piece = self._convex_piece(solid)
                return None if piece is None else Surface([piece], opaque, pad)

            self._shape(surface)

    def prism_walls(
        self,
        layer: int,
        footprint: Shape2,
        z0: float,
        z1: float,
        *,
        _frame: _Frame | None = None,
        **style: Style,
    ) -> None:
        """Draw the camera-facing walls of an extruded footprint as one seamless shape."""
        outer, *holes = as_rings(footprint, 2)
        walls = [f for f in prism_faces(footprint, z0, z1) if f.name not in ("+z", "-z")]
        if _frame is not None:
            # A placed part: the walls move with it, kept in order so runs stay runs.
            walls = [_frame.face(wall, keep_order=True) for wall in walls]
        facing = {id(face) for face in self.cam.visible(walls)}
        # prism_faces lists the hole walls first, then the outer ones.  The holes go
        # in a path of their own, painted first, so a stroke along a hole's far
        # wall stays under the outer walls; each ring keeps its edge indices.
        k = len(walls) - len(outer)
        if holes:
            named = {"id": f"{style['id']}-holes"} if style.get("id") else {}
            self._wall_strips(layer, walls[:k], [len(h) for h in holes], facing, {**style, **named})
        self._wall_strips(layer, walls[k:], [len(outer)], facing, dict(style))

    def _wall_strips(
        self,
        layer: int,
        walls: list[Face],
        rings: list[int],
        facing: set[int],
        style: dict[str, Style],
    ) -> None:
        """One path of the facing runs of walls around ``rings`` boundaries of these lengths."""
        outlines: list[Array] = []
        for lo, hi in itertools.pairwise(np.cumsum([0, *rings]).tolist()):
            ring = walls[lo:hi]
            n = len(ring)
            if n > 1 and not np.array_equal(ring[0].points[1], ring[1].points[0]):
                ring = ring[::-1]
            for start, count in _runs([id(face) in facing for face in ring]):
                indices = [(start + k) % n for k in range(count)]
                bottom = [ring[i].points[0] for i in indices] + [ring[indices[-1]].points[1]]
                top = [ring[indices[-1]].points[2]] + [ring[i].points[3] for i in reversed(indices)]
                outlines.append(self.cam.project(np.array(bottom + top)))
                self._grow(outlines[-1])
        if not outlines:
            return
        depth = self._depth(np.vstack([wall.points for wall in walls]))
        self._emit(layer, svg.Path(d=_path(outlines, closed=True), **style), depth)
        shown = [wall for wall in walls if id(wall) in facing]
        opaque, pad = _coverage(style)

        def surface() -> Surface | None:
            pieces = [piece for wall in shown if (piece := self._planar_piece(wall.points))]
            return Surface(pieces, opaque, pad) if pieces else None

        self._shape(surface)

    def arrow(
        self,
        layer: int,
        origin: Point3,
        direction: Point3,
        length: float,
        *,
        normal: Point3 | Literal["camera"],
        shaft_w: float,
        head_w: float,
        head_len: float,
        pivot: Pivot = "tail",
        **style: Style,
    ) -> None:
        """Flat arrow, as :func:`~vecview.shapes.arrow_shape`, drawn as a polygon."""
        if isinstance(normal, str):
            if normal != "camera":
                raise ValueError(f"normal must be a vector or 'camera', got {normal!r}")
            normal = self._facing_normal(direction)
        shape = arrow_shape(origin, direction, length, normal, shaft_w, head_w, head_len, pivot)
        self.polygon(layer, shape, **style)

    def line_arrow(
        self,
        layer: int,
        path: Points3,
        *,
        normal: Point3 | Literal["camera"],
        head_w: float,
        head_len: float,
        at: float = 1.0,
        back: Mapping[str, Style] | None = None,
        **style: Style,
    ) -> None:
        """A stroked line along ``path`` with a flat head on it, ``at`` along its length."""
        pts = distinct(as_points(path))
        length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        half = min(head_len, length) / 2
        middle = min(max(at * length, half), length - half)
        before, neck = cut_polyline(pts, middle - half)
        _, tip = cut_polyline(pts, middle + half)
        if isinstance(normal, str):
            normal = self._facing_normal(tip - neck)
        across = np.cross(unit(normal), tip - neck)
        if float(np.linalg.norm(across)) < 1e-12 * max(float(np.linalg.norm(tip - neck)), 1.0):
            raise ValueError("line_arrow: the head points along normal, so it has no width")
        side = unit(across) * head_w / 2
        base = style.pop("id", None)
        head: dict[str, Style] = {"fill": style["stroke"]} if "stroke" in style else {}
        if "opacity" in style:
            head["opacity"] = style["opacity"]
        if "stroke_opacity" in style:
            head["fill_opacity"] = style["stroke_opacity"]
        if base is not None:
            style["id"], head["id"] = base, f"{base}-head"
        # At the end the line stops at the head's base; elsewhere it runs through.
        line = before if middle + half >= length else pts
        if len(line) > 1:
            self.polyline(layer, line, back=back, **style)
        self.polygon(layer, np.array([neck + side, tip, neck - side]), **head)

    def _facing_normal(self, direction: Point3) -> Array:
        """Normal of the plane through ``direction`` that shows the widest arrow.

        The arrow's width runs along some ``s`` perpendicular to its axis; this
        picks the ``s`` whose screen projection is longest -- the top singular
        vector of the camera matrix restricted to that perpendicular plane.  For
        an orthographic camera that is the plane facing the viewer; for an
        oblique one, ``view`` would give a narrower arrow, so it is not used.
        """
        cam = _parallel(self.cam, "face an arrow toward the camera")
        d = unit(direction)
        if float(np.linalg.norm(cam.matrix @ d)) < 1e-9:
            raise ValueError(
                "arrow points along the projection ray, so no plane through it faces the camera"
            )
        e1, e2 = basis_for(d)
        _, _, vt = np.linalg.svd(cam.matrix @ np.column_stack([e1, e2]))
        width = vt[0, 0] * e1 + vt[0, 1] * e2
        n = unit(np.cross(d, width))
        return n if float(np.dot(n, cam.view)) >= 0 else -n

    def edges(
        self,
        layer: int,
        faces: Iterable[Face],
        *,
        back: Mapping[str, Style] | None = None,
        back_layer: int | None = None,
        separate: bool = False,
        trim: float = 0.0,
        **style: Style,
    ) -> None:
        """The edges of a convex solid, split into visible and hidden."""
        given = list(faces)
        base = style.pop("id", None)
        style.setdefault("fill", "none")
        facing = {id(face) for face in self.cam.visible(given)}
        ends: dict[tuple[tuple[float, ...], ...], Array] = {}
        shown: dict[tuple[tuple[float, ...], ...], bool] = {}
        for face in given:
            for ring in (np.asarray(face.points, dtype=np.float64), *face.holes):
                for start, end in zip(ring, np.roll(ring, -1, axis=0), strict=True):
                    a, b = cast(Array, start), cast(Array, end)
                    key = tuple(sorted((tuple(np.round(a, 9)), tuple(np.round(b, 9)))))
                    if key not in ends:
                        along = unit(b - a) * trim
                        ends[key] = np.array([a + along, b - along])
                    shown[key] = shown.get(key, False) or id(face) in facing
        for visible, at, extra, suffix in (
            (True, layer, {}, "front"),
            (False, layer if back_layer is None else back_layer, back, "back"),
        ):
            if extra is None:
                continue
            segments = [ends[key] for key in ends if shown[key] is visible]
            groups = [[seg] for seg in segments] if separate else [segments]
            for k, group in enumerate(groups):
                if not group:
                    continue
                projected = [self.cam.project(seg) for seg in group]
                for seg in projected:
                    self._grow(seg)
                attrs: dict[str, Style] = {**style, **extra}
                if base is not None:
                    attrs["id"] = f"{base}-{suffix}-{k}" if separate else f"{base}-{suffix}"
                self._emit(at, svg.Path(d=_path(projected), **attrs), self._depth(np.vstack(group)))
                # Behind another object, a visible edge takes the hidden style and
                # a hidden one disappears.
                hide = back if visible else None
                self._shape(functools.partial(self._line, group, attrs, hide))

    def line_art(
        self,
        layer: int,
        faces: Iterable[Face],
        *,
        crease_deg: float = 30.0,
        back: Mapping[str, Style] | None = None,
        **style: Style,
    ) -> None:
        """A faceted solid's silhouette, creases, and boundaries, as one path."""
        given = list(faces)
        base = style.pop("id", None)
        style.setdefault("fill", "none")
        facing = {id(face) for face in self.cam.visible(given)}
        near, far = feature_lines(given, [id(face) in facing for face in given], crease_deg)
        for runs, extra, suffix, hide in ((near, {}, "front", back), (far, back, "back", None)):
            if extra is None or not runs:
                continue
            projected = [self.cam.project(run) for run in runs]
            for run in projected:
                self._grow(run)
            attrs: dict[str, Style] = {**style, **extra}
            if base is not None:
                attrs["id"] = f"{base}-{suffix}"
            self._emit(layer, svg.Path(d=_path(projected), **attrs), self._depth(np.vstack(runs)))
            # Behind another surface, a near-side line takes the back style and
            # a far-side one disappears, as for edges.
            self._shape(functools.partial(self._line, runs, attrs, hide))

    def text(
        self,
        layer: int,
        pt3: Point3,
        s: TextContent,
        dx: float = 0.0,
        dy: float = 0.0,
        size: float = 22.0,
        **style: Style,
    ) -> None:
        """Text anchored at a projected world point, offset by ``(dx, dy)`` on screen."""
        x, y = self.cam.at(pt3)
        self._place_text(layer, x + dx, y + dy, s, size, True, self._depth([pt3]), **style)

    def rect2d(
        self,
        layer: int,
        x: float,
        y: float,
        w: float,
        h: float,
        grow: bool = False,
        **style: Style,
    ) -> None:
        """Rectangle in screen coordinates -- a backdrop, glow, or gradient wash."""
        if grow:
            self._grow(np.array([[x, y], [x + w, y + h]]))
        self._emit(
            layer,
            svg.Rect(x=round(x, 1), y=round(y, 1), width=round(w, 1), height=round(h, 1), **style),
        )

    def text2d(
        self,
        layer: int,
        x: float,
        y: float,
        s: TextContent,
        size: float = 22.0,
        grow: bool = True,
        **style: Style,
    ) -> None:
        """Text in screen coordinates; ``s`` as for :meth:`text`."""
        style.setdefault("font_family", DEFAULT_FONT)
        style.setdefault("fill", DEFAULT_TEXT_FILL)
        self._place_text(layer, x, y, s, size, grow, None, **style)

    def _place_text(
        self,
        layer: int,
        x: float,
        y: float,
        s: TextContent,
        size: float,
        grow: bool,
        depth: float | None,
        **style: Style,
    ) -> None:
        """Emit a text element; shared by :meth:`text` and :meth:`text2d`."""
        style.setdefault("font_family", DEFAULT_FONT)
        style.setdefault("fill", DEFAULT_TEXT_FILL)
        if grow:
            # Crude metrics, but enough to keep the fitted viewBox from clipping
            # labels.  Real advance widths would need the font loaded.
            w = 0.56 * size * _text_length(s)
            anchor = style.get("text_anchor", "start")
            x0 = x if anchor == "start" else (x - w if anchor == "end" else x - w / 2)
            self._grow(np.array([[x0, y - 0.82 * size], [x0 + w, y + 0.25 * size]]))
        content = _text_content(s)
        self._emit(
            layer,
            svg.Text(
                x=round(x, 2),
                y=round(y, 2),
                font_size=size,
                **content,
                **style,
            ),
            depth,
        )

    def _order(self, item: tuple[int, int, svg.Element]) -> tuple[int, int, float, int]:
        """Sort key: layer, then visibility within a depth-sorted layer, then insertion.

        In a sorted layer the opaque surfaces come first, in the order
        :meth:`_paint_order` found, everything translucent or stroked is then
        painted back to front over them, and screen-space elements go on top.
        """
        layer, seq, _ = item
        if layer not in self._sorted:
            return (layer, 0, 0.0, seq)
        depth = self._depths.get(seq)
        if depth is None:
            return (layer, 2, 0.0, seq)
        if seq in self._opaque:
            return (layer, 0, float(self._rank.get(seq, 0)), seq)
        return (layer, 1, depth, seq)
