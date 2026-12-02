"""Perspective SVG solids, with analytic ray depths and bounded conic outlines."""

from __future__ import annotations

import functools
import itertools
from collections.abc import Mapping
from typing import Any, cast

import numpy as np
import svg

from vecview._types import Array, Point3, Points3, Style
from vecview._vec import as_points, convex_hull, distinct, unit
from vecview.rendering.python._canvas import _coverage, _runs
from vecview.rendering.python._occlusion import Piece, Surface
from vecview.rendering.python._perspective import (
    circle_basis,
    circle_runs,
    sphere_ellipse,
    sphere_hits,
    sphere_limb,
    sphere_outline,
)
from vecview.rendering.python._perspective_canvas import _clipped_paths, _PerspectiveCanvas
from vecview.rendering.python._perspective_surfaces import (
    end_ellipse,
    end_outline,
    frustum_curves,
    frustum_hits,
    frustum_outline,
)
from vecview.rendering.python._svg import _ellipse_element, _named, _path
from vecview.shapes import Pivot, arrow_tail


class _PerspectiveSolidCanvas(_PerspectiveCanvas):
    """Curved operations share the ordinary scene replay and visibility solver."""

    @property
    def _curve_error(self) -> float:
        return self.tolerance - 0.01  # reserve emitted-coordinate rounding

    def sphere(
        self,
        layer: int,
        center: Point3,
        radius: float,
        *,
        highlight: str | None = None,
        **style: Style,
    ) -> None:
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("sphere radius must be finite and positive")
        c = np.asarray(center, dtype=float)
        outline = sphere_outline(self.cam, c, radius, self._curve_error)
        if len(outline) < 3:
            return
        outline = outline[convex_hull(outline)]
        self._grow(outline)
        attrs = dict(style)
        if highlight is not None:
            attrs["fill"] = self._ball_gradient(style, highlight)
        if self.cam._z([c])[0] - radius >= self.cam.near:
            xy, axes = sphere_ellipse(self.cam, c, radius)
            element = _ellipse_element(xy, axes, **attrs)
            reach = np.linalg.norm(axes, axis=1)
            self._grow(np.array([xy - reach, xy + reach]))
        else:
            limb = sphere_limb(self.cam, c, radius, self._curve_error)
            element = _clipped_paths(
                _path([outline], closed=True), _path(limb) if limb else None, attrs
            )
        self._emit(layer, element, self._depth([c]))
        opaque, pad = _coverage(style)
        self._shape(
            lambda: Surface(
                [self._ray_piece(outline, functools.partial(sphere_hits, self.cam, c, radius))],
                opaque,
                pad,
            )
        )

    def _frustum_parts(
        self,
        a: Array,
        b: Array,
        r0: float,
        r1: float,
        *,
        ends: tuple[bool, bool],
        end_style: Mapping[str, Style] | None,
        highlight: str | None,
        name: str | None,
        style: Mapping[str, Style],
    ) -> tuple[list[svg.Element], Piece | None]:
        curves = frustum_curves(self.cam, a, b, r0, r1, self._curve_error)
        points = np.vstack([p for p, _ in curves]) if curves else np.empty((0, 2))
        if len(points) < 3:
            return [], None
        indices = convex_hull(points)
        outline = points[indices]
        labels = np.concatenate([np.full(len(p), label) for p, label in curves])[indices]
        self._grow(outline)
        body = dict(style)
        if highlight is not None:
            gid = f"{name}-shade"
            lo, hi = outline.min(axis=0), outline.max(axis=0)
            gradient = svg.LinearGradient(
                id=gid,
                x1=float(lo[0]),
                y1=float(lo[1]),
                x2=float(hi[0]),
                y2=float(hi[1]),
                gradientUnits="userSpaceOnUse",
                elements=[
                    svg.Stop(offset=0, stop_color=str(style["fill"])),
                    svg.Stop(offset=0.3, stop_color=highlight),
                    svg.Stop(offset=1, stop_color=str(style["fill"])),
                ],
            )
            self.defs.append(gradient)
            body["fill"] = f"url(#{gid})"
        axis = unit(b - a)
        # Body fill and silhouette stroke are separate so open/cut rims stay uninked.
        fill = {k: v for k, v in body.items() if not k.startswith("stroke")}
        elements: list[svg.Element] = [
            svg.Path(d=_path([outline], closed=True), **_named(name, "body"), **fill)
        ]
        if body.get("stroke") not in (None, "none"):
            edge = {k: v for k, v in body.items() if k.startswith("stroke")}
            visible = [
                not (p == q and (p == 2 or not ends[p]))
                for p, q in zip(labels, np.roll(labels, -1), strict=True)
            ]
            runs = [
                outline[[(start + j) % len(outline) for j in range(count + 1)]]
                for start, count in _runs(visible)
            ]
            if runs:
                elements.append(
                    svg.Path(d=_path(runs), fill="none", **_named(name, "edge"), **edge)
                )
        for k, (center, radius, normal, enabled) in enumerate(
            ((a, r0, -axis, ends[0]), (b, r1, axis, ends[1]))
        ):
            if not enabled or radius <= 0 or np.dot(normal, self.cam.eye - center) <= 0:
                continue
            rim = end_outline(self.cam, center, axis, radius, self._curve_error)
            if len(rim) < 3:
                continue
            attrs = {**style, **(end_style or {}), **_named(name, f"end{k}")}
            if (
                self.cam._z([center])[0] - radius >= self.cam.near
                and (ellipse := end_ellipse(self.cam, center, axis, radius)) is not None
            ):
                elements.append(_ellipse_element(*ellipse, **attrs))
            else:
                arcs = circle_runs(self.cam, center, *circle_basis(axis, radius), self._curve_error)
                elements.append(
                    svg.G(
                        elements=[
                            svg.Path(d=_path([rim], closed=True), stroke="none"),
                            svg.Path(d=_path(arcs), fill="none"),
                        ],
                        **attrs,
                    )
                )
        piece = self._ray_piece(outline, functools.partial(frustum_hits, self.cam, a, b, r0, r1))
        return elements, piece

    def cylinder(
        self,
        layer: int,
        p0: Point3,
        p1: Point3,
        radius: float,
        *,
        r1: float | None = None,
        ends: bool = True,
        end_style: Mapping[str, Style] | None = None,
        highlight: str | None = None,
        slices: int = 1,
        **style: Style,
    ) -> None:
        a, b = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
        r1 = radius if r1 is None else r1
        base = style.pop("id", None)
        opaque, pad = _coverage(style)
        for k in range(slices):
            t0, t1 = k / slices, (k + 1) / slices
            pa, pb = a + t0 * (b - a), a + t1 * (b - a)
            ra, rb = radius + t0 * (r1 - radius), radius + t1 * (r1 - radius)
            name = None if base is None else str(base) if slices == 1 else f"{base}-{k}"
            elements, piece = self._frustum_parts(
                pa,
                pb,
                ra,
                rb,
                ends=(ends and k == 0, ends and k == slices - 1),
                end_style=end_style,
                highlight=highlight,
                name=name,
                style=style,
            )
            if elements and piece is not None:
                named: dict[str, Style] = {} if name is None else {"id": name}
                self._emit(
                    layer,
                    svg.G(elements=elements, **named),
                    self._depth([pa, pb]),
                )
                self._shape(lambda piece=piece: Surface([piece], opaque, pad))

    def arrow3d(
        self,
        layer: int,
        origin: Point3,
        direction: Point3,
        length: float,
        *,
        shaft_r: float,
        head_r: float,
        head_len: float,
        pivot: Pivot = "tail",
        end_style: Mapping[str, Style] | None = None,
        highlight: str | None = None,
        **style: Style,
    ) -> None:
        d = unit(direction)
        tail = arrow_tail(origin, d, length, pivot)
        tip = tail + d * length
        neck = tail + d * max(length - head_len, 0)
        base = style.pop("id", None)
        spec = [(neck, tip, head_r, 0.0, "head")]
        if length > head_len:
            spec.append((tail, neck, shaft_r, shaft_r, "shaft"))
        if np.dot(self.cam.eye - neck, d) >= 0:
            spec.reverse()
        elements, pieces = [], []
        for a, b, r0, r1, part in spec:
            name = None if base is None else f"{base}-{part}"
            drawn, piece = self._frustum_parts(
                a,
                b,
                r0,
                r1,
                ends=(True, False),
                end_style=end_style,
                highlight=highlight,
                name=name,
                style=style,
            )
            elements.extend(drawn)
            if piece is not None:
                pieces.append(piece)
        if elements:
            self._emit(
                layer,
                svg.G(elements=elements, **({} if base is None else {"id": base})),
                self._depth([tail, tip]),
            )
            opaque, pad = _coverage(style)
            self._shape(lambda: Surface(pieces, opaque, pad))

    def tube(
        self, layer: int, pts3: Points3, radius: float, *, chunk: int = 4, **style: Style
    ) -> None:
        import shapely

        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("tube radius must be finite and positive")
        pts = distinct(as_points(pts3))
        base = style.pop("id", None)
        body = style.pop("fill", "#000000")
        edge = style.pop("stroke", None)
        edge_width = float(style.pop("stroke_width", 1.0))
        opaque, _ = _coverage({**style, "fill": body})
        last = len(pts) - 1
        along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        segments: list[Piece | None] = []
        joints: dict[int, Piece] = {}
        for raw_a, raw_b in itertools.pairwise(pts):
            a, b = cast(Array, raw_a), cast(Array, raw_b)
            outline = frustum_outline(self.cam, a, b, radius, radius, self._curve_error)
            segments.append(
                self._ray_piece(
                    outline[convex_hull(outline)],
                    functools.partial(frustum_hits, self.cam, a, b, radius, radius),
                )
                if len(outline) >= 3
                else None
            )
        for i in range(1, last):
            center = pts[i]
            outline = sphere_outline(self.cam, center, radius, self._curve_error)
            if len(outline) >= 3:
                joints[i] = self._ray_piece(
                    outline[convex_hull(outline)],
                    functools.partial(sphere_hits, self.cam, center, radius),
                )

        def pieces_between(start: int, stop: int) -> list[Piece]:
            return [p for p in segments[start:stop] if p is not None] + [
                joints[i] for i in range(max(start, 1), min(stop + 1, last)) if i in joints
            ]

        def region_of(pieces: list[Piece]) -> Any:
            return shapely.union_all([shapely.Polygon(p.outline) for p in pieces])

        def rings_of(region: Any) -> list[Array]:
            return [
                np.asarray(r.coords)[:-1]
                for poly in getattr(region, "geoms", [region])
                if poly.geom_type == "Polygon"
                for r in [poly.exterior, *poly.interiors]
            ]

        for k, start in enumerate(range(0, last, chunk)):
            # Overrun the shorter outline with body colour, as on the parallel
            # path: a chunk boundary is not an inked end of the physical tube.
            stop = min(start + chunk + 3, last)
            pieces = pieces_between(start, stop)
            region = region_of(pieces)
            rings = rings_of(region)
            if not rings:
                continue
            self._grow(np.vstack(rings))
            children: list[svg.Element] = []
            if edge not in (None, "none"):
                inner = region_of(
                    pieces_between(start + 1 if start else 0, min(start + chunk + 2, last))
                )
                # Only true body boundaries can receive ink. In particular the
                # short support's artificial end arcs must not cross the fill.
                before = max(0, int(np.searchsorted(along, along[start] - 2 * radius)) - 1)
                after = min(last, int(np.searchsorted(along, along[stop] + 2 * radius)))
                continuation = region_of(pieces_between(before, after))
                boundary = continuation.boundary.intersection(inner.boundary.buffer(0.001))
                paths = [
                    np.asarray(line.coords)
                    for line in getattr(boundary, "geoms", [boundary])
                    if line.geom_type == "LineString" and not line.is_empty
                ]
                if paths:
                    children.append(
                        svg.Path(
                            d=_path(paths),
                            fill="none",
                            stroke=edge,
                            stroke_width=2 * edge_width,
                            stroke_linejoin="round",
                        )
                    )
            children.append(
                svg.Path(d=_path(rings, closed=True), fill=body, stroke="none", fill_rule="evenodd")
            )
            attrs: dict[str, Style] = {} if base is None else {"id": f"{base}-{k}"}
            self._emit(
                layer,
                svg.G(elements=children, **attrs, **style),
                self._depth(pts[start : stop + 1]),
            )
            chain = (id(pts), k)
            self._shape(
                lambda pieces=pieces, chain=chain: Surface(
                    pieces, opaque, edge_width if edge else 0.0, chain
                )
            )

    def gaussian(
        self,
        layer: int,
        center: Point3,
        u: Point3,
        v: Point3,
        a: float,
        b: float,
        *,
        id: str,
        color: str,
        opacity: float = 1.0,
        extent: float = 2.0,
        stops: int = 9,
        **style: Style,
    ) -> None:
        if a <= 0 or b <= 0 or extent <= 0 or not 0 <= opacity <= 1:
            raise ValueError("Gaussian widths and extent must be positive, opacity in [0, 1]")
        c = np.asarray(center, dtype=float)
        uu, vv = a * unit(u), b * unit(v)
        if abs(np.dot(unit(u), unit(v))) > 1e-9:
            raise ValueError("Gaussian axes must be perpendicular")
        normal = np.cross(uu, vv)
        offset = float(normal @ (c - self.cam.eye))
        if abs(offset) <= 1e-12 * np.linalg.norm(normal) * max(np.linalg.norm(c - self.cam.eye), 1):
            return
        floor = np.exp(-(extent**2))
        rs = np.linspace(0, extent, stops)
        profile = (np.exp(-(rs**2)) - floor) / (1 - floor)
        elements: list[svg.Element] = []
        previous = 0.0
        for alpha in np.linspace(0, opacity, 257)[1:]:
            r = float(np.interp(alpha / opacity if opacity else 0, profile[::-1], rs[::-1]))
            runs = circle_runs(self.cam, c, r * uu, r * vv, self._curve_error)
            if runs:
                outline = np.vstack(runs)
                if len(outline) >= 3:
                    self._grow(outline)
                    elements.append(
                        svg.Path(
                            d=_path([outline], closed=True),
                            fill=color,
                            fill_opacity=float((alpha - previous) / (1 - previous))
                            if previous < 1
                            else 0.0,
                            stroke="none",
                        )
                    )
            previous = float(alpha)
        if not elements:
            return
        self._emit(layer, svg.G(id=id, elements=elements, **style), self._depth([c]))
        # The full support plane supplies depth; opacity never hides another object.
        support = circle_runs(self.cam, c, extent * uu, extent * vv, self._curve_error)
        if support:
            outline = np.vstack(support)

            def depth(xy: Array) -> Array:
                return self.cam.distance * (self.cam._rays(xy) @ normal) / offset

            self._shape(lambda: Surface([Piece(outline, depth)], False))

    def sphere_curve(
        self,
        layer: int,
        center: Point3,
        pts3: Points3,
        *,
        closed: bool = False,
        back: Mapping[str, Style] | None = None,
        back_layer: int | None = None,
        **style: Style,
    ) -> None:
        pts = as_points(pts3)
        if closed:
            pts = np.vstack([pts, pts[:1]])
        c = np.asarray(center, dtype=float)
        radii = np.linalg.norm(pts - c, axis=1)
        if not np.allclose(radii, radii[0], rtol=1e-6, atol=1e-10):
            raise ValueError("sphere_curve points must lie on one sphere")
        side = (pts - c) @ (self.cam.eye - c) - radii[0] ** 2
        runs: dict[bool, list[Array]] = {True: [], False: []}

        def append(front: bool, a: Array, b: Array) -> None:
            previous = runs[front]
            if previous and np.array_equal(previous[-1][-1], a):
                previous[-1] = np.vstack([previous[-1], b])
            else:
                previous.append(np.array([a, b]))

        for i, (raw_a, raw_b) in enumerate(itertools.pairwise(pts)):
            a, b = cast(Array, raw_a), cast(Array, raw_b)
            front = side[i] >= 0
            if front != (side[i + 1] >= 0):
                crossing = a + (b - a) * side[i] / (side[i] - side[i + 1])
                append(bool(front), a, crossing)
                append(not front, crossing, b)
            else:
                append(bool(front), a, b)
        base = style.pop("id", None)
        style.setdefault("fill", "none")
        for front, at, extra, suffix in (
            (True, layer, {}, "front"),
            (False, layer if back_layer is None else back_layer, back, "back"),
        ):
            if extra is not None:
                attrs = {**style, **extra}
                if base is not None:
                    attrs["id"] = f"{base}-{suffix}"
                self._draw_runs(at, runs[front], attrs, back if front else None)
