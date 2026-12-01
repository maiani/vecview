"""Small vector helpers used across the package."""

from __future__ import annotations

import numpy as np

from vecview._types import Array, Point3, Points3, Region, Shape2, Shape3


def unit(v: Point3) -> Array:
    """Normalize ``v``, returning it unchanged if it has zero length.

    A zero vector is passed through rather than raising: degenerate directions
    show up naturally in generated geometry (a wave with zero amplitude, a box
    with zero thickness) and a silent zero draws as nothing, which is the
    intended result.
    """
    a: Array = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(a))
    return a / n if n else a


def as_points(pts: Points3) -> Array:
    """Coerce a point or sequence of points to a ``(n, 3)`` array."""
    a: Array = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    if a.ndim != 2 or a.shape[1] != 3:
        raise ValueError(f"expected world points of shape (n, 3), got {a.shape}")
    return a


def distinct(pts: Array) -> Array:
    """``pts`` without a point that repeats the one before it."""
    return pts[np.r_[True, np.any(np.diff(pts, axis=0) != 0, axis=1)]]


def cut_polyline(pts: Array, distance: float) -> tuple[Array, Array]:
    """The part of a polyline up to ``distance`` along it, and the point there.

    ``pts`` has no repeated consecutive points; a distance past either end is
    clamped to it.
    """
    steps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    run = np.r_[0.0, np.cumsum(steps)]
    at = min(max(float(distance), 0.0), float(run[-1]))
    k = int(np.searchsorted(run, at, side="right"))  # the first vertex past ``at``
    if k >= len(pts):
        return pts.copy(), pts[-1].copy()
    t = (at - run[k - 1]) / steps[k - 1]
    if t == 0.0:
        return pts[:k].copy(), pts[k - 1].copy()
    point = pts[k - 1] + (pts[k] - pts[k - 1]) * t
    return np.vstack([pts[:k], point]), point


def as_rings(shape: Shape2 | Shape3, dim: int) -> list[Array]:
    """Normalize a region or plain ring, refusing ambiguous lists of rings."""
    if isinstance(shape, Region):
        out = list(shape.rings)
    else:
        try:
            out = [np.asarray(shape, dtype=np.float64)]
        except (TypeError, ValueError) as error:
            raise ValueError(
                "pass Region(exterior, holes), or process each component separately"
            ) from error
    for ring in out:
        if isinstance(shape, Region) and ring.ndim == 2 and (ring.shape[1], dim) == (2, 3):
            raise ValueError(
                "a 2D region given where 3D points are needed: lift it with outlines.to_plane"
            )
        if ring.ndim != 2 or ring.shape[1] != dim:
            raise ValueError(
                f"expected one ring of shape (n, {dim}); use Region(exterior, holes) "
                "for holes and process disconnected components separately"
            )
        if not np.isfinite(ring).all():
            raise ValueError("ring coordinates must be finite")
    return out


def basis_for(normal: Point3) -> tuple[Array, Array]:
    """Two orthonormal in-plane directions for the plane with the given normal.

    The choice of in-plane rotation is arbitrary but deterministic, which is
    what matters for reproducible output.
    """
    n = unit(normal)
    x, y, z = n
    # Cross with the z or x axis, choosing the one away from the pole.
    a = unit((y, -x, 0.0) if abs(z) < 0.9 else (0.0, z, -y))
    ax, ay, az = a
    return a, np.array((y * az - z * ay, z * ax - x * az, x * ay - y * ax))


def convex_hull(pts2: Array) -> list[int]:
    """Indices of the 2D convex hull of ``pts2`` (Andrew's monotone chain).

    Counter-clockwise in a y-up frame, which is clockwise on an SVG screen.
    Collinear boundary points are dropped. Ties break on index, so the result is
    deterministic for repeated points.
    """
    # The chain visits each vertex several times. Unpack coordinates once.
    points = pts2.tolist()
    order = sorted(range(len(points)), key=points.__getitem__)

    def turn(o: int, a: int, b: int) -> float:
        ox, oy = points[o]
        ax, ay = points[a]
        bx, by = points[b]
        return (ax - ox) * (by - oy) - (ay - oy) * (bx - ox)

    chains: list[list[int]] = []
    for sequence in (order, order[::-1]):
        chain: list[int] = []
        for i in sequence:
            while len(chain) >= 2 and turn(chain[-2], chain[-1], i) <= 0:
                chain.pop()
            chain.append(i)
        chains.append(chain[:-1])
    return chains[0] + chains[1]


__all__ = ["as_points", "as_rings", "basis_for", "convex_hull", "unit"]
