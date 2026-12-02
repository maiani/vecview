"""Perspective emission of planar geometry and world-anchored annotations."""

from __future__ import annotations

import dataclasses
import functools
import json
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal, cast

import numpy as np
import svg

from vecview._elements import Align, TextContent
from vecview._types import Array, Point3, Points3, Shape3, Style
from vecview._vec import as_points, as_rings, basis_for, convex_hull, cut_polyline, distinct, unit
from vecview.projections import PerspectiveCamera
from vecview.rendering.python._canvas import _coverage
from vecview.rendering.python._line_art import feature_lines
from vecview.rendering.python._occlusion import Line, Piece, Surface, planar_depth, plane_through
from vecview.rendering.python._perspective import clip_region, clip_runs, hull_points
from vecview.rendering.python._solids import _SolidCanvas
from vecview.rendering.python._svg import _path
from vecview.shapes import Face, Pivot, arrow_shape, arrow_tail

_GROUP_FIELDS = frozenset(f.name for f in dataclasses.fields(svg.G))


def _clipped_paths(
    fill_d: list[svg.PathData], edge_d: list[svg.PathData] | None, attrs: Mapping[str, Style]
) -> svg.G:
    """Fill the cut boundary and stroke only original edges, as one styled object."""
    group, fill, edge = {}, {}, {}
    for key, value in attrs.items():
        if key.startswith(("stroke", "marker_")) or key == "pathLength":
            edge[key] = value
        elif key in _GROUP_FIELDS:
            group[key] = value
        else:
            fill[key] = edge[key] = value
    paths: list[svg.Element] = [svg.Path(d=fill_d, stroke="none", **fill)]
    if edge_d:
        paths.append(svg.Path(d=edge_d, fill="none", **edge))
    return svg.G(elements=paths, **group)


class _PerspectiveCanvas(_SolidCanvas):
    """Selected once per render; the parallel canvas keeps its existing path."""

    cam: PerspectiveCamera

    def __init__(self, cam: PerspectiveCamera, tolerance: float = 0.1) -> None:
        super().__init__(cam)
        self.cam = cam
        self.tolerance = tolerance
        self._visibility_scale = 0.0

    def _depth(self, pts3: Points3) -> float:
        z = np.maximum(self.cam._z(pts3), self.cam.near)
        q = self.cam.distance / z
        self._visibility_scale = max(self._visibility_scale, float(q.max()))
        return float(np.mean(q))

    def _emit(self, layer: int, element: svg.Element, depth: float | None = None) -> None:
        seq = self._seq
        super()._emit(layer, element, depth)
        if depth is not None:
            self._depths[seq] = float(f"{depth:.12g}")

    def _planar_piece(self, pts3: Points3) -> Piece | None:
        pts = as_points(pts3)
        screen = self.cam.project(pts)
        plane = plane_through(screen, self.cam._q(pts))
        return None if plane is None else Piece(screen, planar_depth(plane), plane)

    def _convex_piece(self, faces: Sequence[Face]) -> Piece | None:
        points = hull_points(self.cam, np.vstack([f.points for f in faces]))
        if not len(points):
            return None
        projected = self.cam.project(points)
        outline = projected[convex_hull(projected)]
        normals = np.array([f.normal for f in faces])
        offset = np.array([np.dot(f.normal, f.points[0] - self.cam.eye) for f in faces])

        def hit(xy: Array) -> Array:
            denominator = self.cam._rays(xy) @ normals.T
            t = np.divide(
                offset,
                denominator,
                out=np.full_like(denominator, np.inf),
                where=abs(denominator) > 1e-14,
            )
            enter = np.max(np.where(denominator < -1e-14, t, -np.inf), axis=1)
            leave = np.min(np.where(denominator > 1e-14, t, np.inf), axis=1)
            parallel_miss = np.any((abs(denominator) <= 1e-14) & (offset < 0), axis=1)
            chosen = np.where(enter >= self.cam.near, enter, leave)
            return np.where(
                (leave >= np.maximum(enter, self.cam.near)) & ~parallel_miss, chosen, np.inf
            )

        return self._ray_piece(outline, hit)

    def _ray_piece(self, outline: Array, hit: Any) -> Piece:
        """Screen-space stroke overhang uses the nearest silhouette's depth."""

        def depth(xy: Array) -> Array:
            z = hit(xy)
            missing = ~np.isfinite(z)
            if np.any(missing):
                import shapely

                border = shapely.LineString(np.vstack([outline, outline[:1]]))
                points = shapely.points(xy[missing])
                closest = shapely.get_point(shapely.shortest_line(points, border), -1)
                inward = shapely.get_coordinates(closest)
                inward += 1e-7 * (outline.mean(axis=0) - inward)
                z[missing] = hit(inward)
            return np.divide(self.cam.distance, z, out=np.zeros_like(z), where=np.isfinite(z))

        # Let the visibility solver include the stroke overhang in coverage.
        # Analytic hit coverage alone would leave a gap between adjacent pieces.
        return Piece(outline, depth)

    def _line(
        self, runs3: Sequence[Array], style: Mapping[str, Style], back: Mapping[str, Style] | None
    ) -> Line:
        clipped = [part for run in runs3 for part in clip_runs(self.cam, run)]
        line = super()._line(clipped, style, back)
        line.runs = [(self.cam.project(run), self.cam._q(run)) for run in clipped]
        if all(attrs.get("stroke_dasharray") in (None, "none") for attrs in (style, back or {})):
            return line

        def phase(point: Array) -> float:
            nearest, distance = np.inf, 0.0
            for screen, _ in line.runs:
                delta = np.diff(screen, axis=0)
                lengths = np.linalg.norm(delta, axis=1)
                squared = lengths**2
                t = np.clip(
                    np.divide(
                        np.sum((point - screen[:-1]) * delta, axis=1),
                        squared,
                        out=np.zeros_like(squared),
                        where=squared > 0,
                    ),
                    0,
                    1,
                )
                errors = np.linalg.norm(screen[:-1] + t[:, None] * delta - point, axis=1)
                i = int(np.argmin(errors))
                if errors[i] < nearest:
                    nearest = errors[i]
                    distance = float(lengths[:i].sum() + t[i] * lengths[i])
            return distance

        def rebuild(visible: list[Array], hidden: list[Array]) -> list[svg.Element]:
            output: list[svg.Element] = []
            for runs, extra, suffix in ((visible, {}, ""), (hidden, back, "-hidden")):
                if not runs or extra is None:
                    continue
                attrs: dict[str, Style] = {**style, **extra}
                if style.get("id") is not None:
                    attrs["id"] = f"{style['id']}{suffix}"
                if attrs.get("stroke_dasharray") in (None, "none"):
                    output.append(svg.Path(d=_path(runs), **attrs))
                else:
                    # Each run restarts the dash pattern, so it needs its own
                    # offset; the group keeps only the id, as svg.G does not
                    # take every stroke attribute (linecap, linejoin, ...).
                    offset = float(attrs.pop("stroke_dashoffset", 0) or 0)
                    named = {} if (name := attrs.pop("id", None)) is None else {"id": name}
                    paths: list[svg.Element] = [
                        svg.Path(d=_path([run]), stroke_dashoffset=offset + phase(run[0]), **attrs)
                        for run in runs
                    ]
                    output.append(svg.G(elements=paths, **named))
            return output

        line.rebuild = rebuild
        return line

    def _draw_runs(
        self,
        layer: int,
        runs: Sequence[Array],
        style: Mapping[str, Style],
        back: Mapping[str, Style] | None = None,
    ) -> None:
        clipped = [part for run in runs for part in clip_runs(self.cam, run)]
        if not clipped:
            return
        projected = [self.cam.project(run) for run in clipped]
        self._grow(np.vstack(projected))
        self._emit(layer, svg.Path(d=_path(projected), **style), self._depth(np.vstack(clipped)))
        self._shape(functools.partial(self._line, clipped, style, back))

    def polygon(self, layer: int, pts3: Shape3, **style: Style) -> None:
        rings = as_rings(pts3, 3)
        if style.get("fill") == "none":
            closed = [np.vstack([r, r[:1]]) for r in rings]
            if np.any(self.cam._z(np.vstack(rings)) < self.cam.near):
                self._draw_runs(layer, closed, style)  # the cut ends are real ends
                return
            # Wholly in front: one closed path, every corner joined, as in parallel.
            projected = [self.cam.project(r) for r in rings]
            self._grow(np.vstack(projected))
            element = svg.Path(d=_path(projected, closed=True), **style)
            self._emit(layer, element, self._depth(np.vstack(rings)))
            self._shape(functools.partial(self._line, closed, style, None))
            return
        regions = clip_region(self.cam, pts3)
        if not regions:
            return
        projected = [[self.cam.project(r) for r in region.rings] for region in regions]
        flat = [r for group in projected for r in group]
        self._grow(np.vstack(flat))
        clipped = np.any(self.cam._z(np.vstack(rings)) < self.cam.near)
        opaque, pad = _coverage(style)
        attrs: dict[str, Style] = {"fill_rule": "evenodd", **style}
        if clipped and pad:
            edge_d: list[svg.PathData] = []
            for ring in rings:
                outside = np.flatnonzero(self.cam._z(ring) < self.cam.near)
                if len(outside):
                    # Start outside so the join at the first vertex stays inside one run.
                    ring = np.roll(ring, -outside[0], axis=0)
                    runs = clip_runs(self.cam, np.vstack([ring, ring[:1]]))
                    edge_d.extend(_path([self.cam.project(p) for p in runs]))
                else:
                    edge_d.extend(_path([self.cam.project(ring)], closed=True))
            element: svg.Element = _clipped_paths(_path(flat, closed=True), edge_d, attrs)
        else:
            element = svg.Path(d=_path(flat, closed=True), **attrs)
        self._emit(layer, element, self._depth(np.vstack([r.exterior for r in regions])))

        def surface() -> Surface | None:
            pieces = []
            for region, screen in zip(regions, projected, strict=True):
                piece = self._planar_piece(region.exterior)
                if piece is not None:
                    piece.holes = screen[1:]
                    pieces.append(piece)
            return (
                Surface(pieces, opaque, pad, redraw=len(pieces) == 1 and not clipped)
                if pieces
                else None
            )

        self._shape(surface)

    def polyline(
        self, layer: int, pts3: Points3, *, back: Mapping[str, Style] | None = None, **style: Style
    ) -> None:
        style.setdefault("fill", "none")
        self._draw_runs(layer, [as_points(pts3)], style, back)

    def plane(
        self, layer: int, origin: Point3, u_edge: Point3, v_edge: Point3, *, id: str, **style: Style
    ) -> None:
        u, v, o = np.asarray(u_edge), np.asarray(v_edge), np.asarray(origin)
        if np.linalg.norm(np.cross(u, v)) <= 1e-12 * np.linalg.norm(u) * np.linalg.norm(v):
            raise ValueError("plane edges must span a nondegenerate rectangle")
        h = self.cam._plane(o, u, v)
        quad = np.array([o, o + u, o + u + v, o + v])
        regions = clip_region(self.cam, quad)
        for region in regions:
            self._grow(self.cam.project(region.exterior))
        data = {
            "vecview-plane": "projective-v1",
            "homography": json.dumps(h.tolist(), separators=(",", ":")),
            "near": str(self.cam.near),
            "tolerance": str(self.tolerance),
        }
        self._emit(layer, svg.G(id=id, data=data, **style), self._depth([o + (u + v) / 2]))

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
        if self.cam._z([pt3])[0] >= self.cam.near:
            super().slot(
                layer, pt3, w, h, id=id, align=align, dx=dx, dy=dy, content=content, **style
            )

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
        if self.cam._z([pt3])[0] >= self.cam.near:
            super().text(layer, pt3, s, dx, dy, size, **style)

    def silhouette(self, layer: int, solid: Iterable[Face] | Points3, **style: Style) -> None:
        given = list(solid)
        faces = [f for f in given if isinstance(f, Face)]
        pts = np.vstack([f.points for f in faces]) if faces else as_points(cast(Points3, given))
        retained = hull_points(self.cam, pts)
        if not len(retained):
            return
        p = self.cam.project(retained)
        outline = p[convex_hull(p)]
        self._grow(outline)
        self._emit(layer, svg.Path(d=_path([outline], closed=True), **style), self._depth(retained))
        if faces:
            opaque, pad = _coverage(style)
            self._shape(
                lambda: (
                    Surface([piece], opaque, pad) if (piece := self._convex_piece(faces)) else None
                )
            )

    def _wall_strips(
        self,
        layer: int,
        walls: list[Face],
        rings: list[int],
        facing: set[int],
        style: dict[str, Style],
    ) -> None:
        import shapely

        regions = [r for f in walls if id(f) in facing for r in clip_region(self.cam, f.points)]
        if not regions:
            return
        outlines = [self.cam.project(r.exterior) for r in regions]
        merged = shapely.union_all([shapely.Polygon(p) for p in outlines])
        paths = []
        for poly in getattr(merged, "geoms", [merged]):
            paths += [np.asarray(r.coords)[:-1] for r in [poly.exterior, *poly.interiors]]
        self._grow(np.vstack(paths))
        self._emit(
            layer,
            svg.Path(d=_path(paths, closed=True), fill_rule="evenodd", **style),
            self._depth(np.vstack([r.exterior for r in regions])),
        )
        opaque, pad = _coverage(style)
        self._shape(
            lambda: Surface(
                [p for r in regions if (p := self._planar_piece(r.exterior))], opaque, pad
            )
        )

    def _normal_at(self, direction: Point3, point: Point3) -> Array | None:
        if self.cam._z([point])[0] <= 0:
            return None
        d = unit(direction)
        differential = self.cam._differential(point)
        if np.linalg.norm(differential @ d) <= 1e-12 * max(np.linalg.norm(differential), 1.0):
            return None
        u, v = basis_for(d)
        _, _, vt = np.linalg.svd(differential @ np.column_stack([u, v]))
        normal = unit(np.cross(d, vt[0, 0] * u + vt[0, 1] * v))
        return normal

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
        if isinstance(normal, str):
            midpoint = (
                arrow_tail(origin, unit(direction), length, pivot) + unit(direction) * length / 2
            )
            tail = arrow_tail(origin, unit(direction), length, pivot)
            retained = clip_runs(self.cam, np.array([tail, tail + unit(direction) * length]))
            if retained:
                midpoint = retained[0].mean(axis=0)
            resolved = self._normal_at(direction, midpoint)
            if resolved is None:
                return
            normal = resolved
        pts = arrow_shape(origin, direction, length, normal, shaft_w, head_w, head_len, pivot)
        self.polygon(layer, pts, **style)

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
        pts = distinct(as_points(path))
        length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        half = min(head_len, length) / 2
        middle = min(max(at * length, half), length - half)
        _, neck = cut_polyline(pts, middle - half)
        _, tip = cut_polyline(pts, middle + half)
        if isinstance(normal, str):
            resolved = self._normal_at(tip - neck, (tip + neck) / 2)
            if resolved is None:
                self.polyline(layer, pts, back=back, **style)
                return
            normal = resolved
        super().line_arrow(
            layer, pts, normal=normal, head_w=head_w, head_len=head_len, at=at, back=back, **style
        )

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
        given = list(faces)
        base = style.pop("id", None)
        style.setdefault("fill", "none")
        facing = {id(f) for f in self.cam.visible(given)}
        ends: dict[tuple, Array] = {}
        shown: dict[tuple, bool] = {}
        for face in given:
            for ring in (face.points, *face.holes):
                for raw_a, raw_b in zip(ring, np.roll(ring, -1, axis=0), strict=True):
                    a, b = cast(Array, raw_a), cast(Array, raw_b)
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
            segments = [ends[k] for k in ends if shown[k] is visible]
            groups = [[seg] for seg in segments] if separate else [segments]
            for k, group in enumerate(groups):
                attrs: dict[str, Style] = {**style, **extra}
                if base is not None:
                    attrs["id"] = f"{base}-{suffix}-{k}" if separate else f"{base}-{suffix}"
                self._draw_runs(at, group, attrs, back if visible else None)

    def line_art(
        self,
        layer: int,
        faces: Iterable[Face],
        *,
        crease_deg: float = 30.0,
        back: Mapping[str, Style] | None = None,
        **style: Style,
    ) -> None:
        given = list(faces)
        base = style.pop("id", None)
        style.setdefault("fill", "none")
        facing = {id(f) for f in self.cam.visible(given)}
        front, rear = feature_lines(given, [id(f) in facing for f in given], crease_deg)
        for runs, extra, suffix in ((front, {}, "front"), (rear, back, "back")):
            if extra is not None:
                attrs: dict[str, Style] = {**style, **extra}
                if base is not None:
                    attrs["id"] = f"{base}-{suffix}"
                self._draw_runs(layer, runs, attrs, back if suffix == "front" else None)
