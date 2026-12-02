"""SVG emission for the Python renderer's projected geometry and labels."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import replace
from html import escape

import numpy as np
import svg

from vecview._elements import TextContent
from vecview._types import Array, Style


def _points(projected: Array, ndigits: int = 2) -> list[svg.Point]:
    """Projected coordinates as the ``x,y`` pairs ``svg.py`` wants for ``points``."""
    # Adding 0.0 turns the -0.0 that rounding can produce into 0.0.
    return [
        svg.Point(round(x, ndigits) + 0.0, round(y, ndigits) + 0.0) for x, y in projected.tolist()
    ]


def _face_id(base: str, name: str) -> str:
    """Per-face id derived from a base and a face name.

    ``+`` is not a legal XML name character, so the sign is spelled out:
    ``"slab"`` and ``"+z"`` give ``"slab-pz"``.
    """
    return f"{base}-{name.replace('+', 'p').replace('-', 'm')}"


def _num(x: float, ndigits: int = 2) -> float:
    """``x`` rounded for emission, with the ``-0.0`` rounding can produce made ``0.0``."""
    return round(float(x), ndigits) + 0.0


def _path(runs: Iterable[Array], *, closed: bool = False) -> list[svg.PathData]:
    """Path commands tracing each run of screen points as its own subpath."""
    commands: list[svg.PathData] = []
    for run in runs:
        first, *rest = _points(run)
        commands.append(svg.M(first.x, first.y))
        commands += [svg.L(p.x, p.y) for p in rest]
        if closed:
            commands.append(svg.Z())
    return commands


def _ellipse_axes(axes: Array) -> tuple[float, float, float, Array]:
    """Semi-axes, rotation in degrees, and major direction of ``axes @ (cos t, sin t)``.

    The rotation is folded into ``(-90, 90]``, so the same ellipse always
    gets the same attributes.
    """
    u, s, _ = np.linalg.svd(axes)
    major: Array = u[:, 0]
    angle = math.degrees(math.atan2(float(major[1]), float(major[0])))
    if angle > 90.0:
        angle, major = angle - 180.0, -major
    elif angle <= -90.0:
        angle, major = angle + 180.0, -major
    return float(s[0]), float(s[1]), angle, major


_CORNERS = frozenset({"stroke_linejoin", "stroke_linecap", "stroke_miterlimit"})
"""Stroke attributes that only shape corners and open ends."""


def _ellipse_element(center: Array, axes: Array, **style: Style) -> svg.Element:
    """The ellipse ``center + axes @ (cos t, sin t)`` as a native SVG shape.

    A ``<circle>`` when the semi-axes agree -- a sphere, or a face-on disk,
    under an orthographic camera -- and a rotated ``<ellipse>`` otherwise, so
    the result stays a shape Inkscape edits as one rather than a path.

    A smooth closed curve has no corners or ends, so the join and cap of a
    style shared with the rest of a solid are left off: they would do nothing,
    and svg.py has no such attributes for these shapes.
    """
    style = {k: v for k, v in style.items() if k not in _CORNERS}
    rx, ry, angle, _ = _ellipse_axes(axes)
    cx, cy = _num(center[0]), _num(center[1])
    if abs(rx - ry) <= 1e-9 * max(rx, 1.0):
        return svg.Circle(cx=cx, cy=cy, r=_num(rx, 3), **style)
    rotation = _num(angle, 3)
    transform: list[svg.Transform] | None = [svg.Rotate(rotation, cx, cy)] if rotation else None
    return svg.Ellipse(cx=cx, cy=cy, rx=_num(rx, 3), ry=_num(ry, 3), transform=transform, **style)


def _text_length(s: TextContent) -> int:
    """Characters in a label, for the nominal-width bounding-box estimate."""
    return len(s) if isinstance(s, str) else sum(len(run.text or "") for run in s)


def _escaped_runs(runs: Sequence[svg.Element]) -> list[svg.Element]:
    """Copies of ``svg.TSpan`` runs with their text escaped; the runs given are left as they are."""
    return [
        replace(
            run,
            text=None if run.text is None else escape(run.text, quote=False),
            elements=None if run.elements is None else _escaped_runs(run.elements),
        )
        if isinstance(run, svg.TSpan)
        else run
        for run in runs
    ]


def _text_content(s: TextContent) -> dict[str, Style]:
    """A label as ``svg.Text`` content, escaped: svg.py writes text as it is given.

    Without this, a label such as ``B < 0`` or ``Smith & Jones`` would make the
    document unreadable.
    """
    if isinstance(s, str):
        return {"text": escape(s, quote=False)}
    return {"elements": _escaped_runs(list(s))}


def _named(base: str | None, suffix: str) -> dict[str, Style]:
    """``{"id": "{base}-{suffix}"}``, or nothing when there is no base id."""
    return {} if base is None else {"id": f"{base}-{suffix}"}


def _slug(color: str) -> str:
    """A colour reduced to characters that are safe in an XML id."""
    return re.sub(r"[^0-9A-Za-z]+", "", color).lower() or "c"
