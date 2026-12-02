"""Numeric clipping and conic sampling for the perspective renderer."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import cast

import numpy as np

from vecview._planar import _clip_region
from vecview._types import Array, Region, Shape3
from vecview._vec import as_rings, basis_for, unit
from vecview.projections import PerspectiveCamera


def clip_runs(cam: PerspectiveCamera, points: Array) -> list[Array]:
    """Intersect a polyline with the retained half-space, preserving its runs."""
    z = cam._z(points)
    runs: list[Array] = []
    current: list[Array] = []
    for i, (raw_a, raw_b) in enumerate(itertools.pairwise(points)):
        a, b = cast(Array, raw_a), cast(Array, raw_b)
        za, zb = z[i], z[i + 1]
        ina, inb = za >= cam.near, zb >= cam.near
        if ina and not current:
            current.append(a)
        if ina != inb:
            cross = a + (b - a) * ((cam.near - za) / (zb - za))
            current.append(cross)
        if inb:
            current.append(b)
        elif current:
            if len(current) >= 2:
                runs.append(np.array(current))
            current = []
    if len(current) >= 2:
        runs.append(np.array(current))
    return runs


def _clip_ring(cam: PerspectiveCamera, ring: Array) -> Array:
    """One closed ring cut by the near plane, whether or not it is planar."""
    z = cam._z(ring)
    out = []
    for i, (a, b) in enumerate(zip(ring, np.roll(ring, -1, axis=0), strict=True)):
        za, zb = z[i], z[(i + 1) % len(ring)]
        if za >= cam.near:
            out.append(a)
        if (za >= cam.near) != (zb >= cam.near):
            out.append(a + (b - a) * ((cam.near - za) / (zb - za)))
    return np.array(out).reshape(-1, 3)


def clip_region(cam: PerspectiveCamera, shape: Shape3) -> list[Region]:
    """Clip a polygon to the near plane, retaining holes and disconnected areas.

    Like a parallel camera, a polygon wholly in front is drawn through its
    vertices whether or not they are coplanar. A planar polygon is cut in its
    plane, so every piece is its own region; a warped one ring by ring.
    """
    rings = as_rings(shape, 3)
    pts = rings[0]
    region = Region(pts, rings[1:])
    z = cam._z(np.vstack(rings))
    if np.all(z >= cam.near):
        return [region]
    if np.all(z < cam.near):
        return []
    normal = np.cross(pts, np.roll(pts, -1, axis=0)).sum(axis=0)
    size = float(np.ptp(np.vstack(rings), axis=0).max())
    if np.linalg.norm(normal) <= 1e-12 * size**2:
        return []
    normal = unit(normal)
    if all(np.abs((ring - pts[0]) @ normal).max() <= 1e-9 * size for ring in rings):
        return _clip_region(region, normal, cam.eye - cam.near * cam._view, cam._view, 0.0)
    exterior = _clip_ring(cam, pts)
    if len(exterior) < 3:
        return []
    holes = [h for h in (_clip_ring(cam, ring) for ring in rings[1:]) if len(h) >= 3]
    return [Region(exterior, holes)]


def hull_points(cam: PerspectiveCamera, points: Array) -> Array:
    """Vertices of a clipped convex hull, without needing its face topology.

    All pairwise chords include the hull's edges; extra interior intersections
    cannot change the resulting projected convex hull.
    """
    z = cam._z(points)
    inside, outside = points[z >= cam.near], points[z < cam.near]
    if not len(inside):
        return np.empty((0, 3))
    if not len(outside):
        return inside
    zi, zo = cam._z(inside), cam._z(outside)
    t = (cam.near - zi[:, None]) / (zo[None, :] - zi[:, None])
    cross = inside[:, None, :] + t[:, :, None] * (outside[None, :, :] - inside[:, None, :])
    return np.vstack([inside, cross.reshape(-1, 3)])


def trig_roots(a: float, b: float, c: float) -> list[float]:
    """Roots of a + b cos(t) + c sin(t), in [0, 2 pi)."""
    r = math.hypot(b, c)
    if r == 0 or abs(a) > r:
        return []
    shift, delta = math.atan2(c, b), math.acos(np.clip(-a / r, -1, 1))
    return sorted({(shift - delta) % math.tau, (shift + delta) % math.tau})


def _trig_min(coeff: Array, lo: float, hi: float) -> float:
    a, b, c = coeff
    angles = [lo, hi]
    for t in (math.atan2(c, b), math.atan2(c, b) + math.pi):
        t %= math.tau
        if lo <= t <= hi:
            angles.append(t)
    return min(float(a + b * math.cos(t) + c * math.sin(t)) for t in angles)


def conic_arc(matrix: Array, lo: float, hi: float, tolerance: float) -> Array:
    """Sample (a+b cos t+c sin t)/(d+e cos t+f sin t) with a chord-error bound.

    The interpolation remainder is bounded by h² max|p''|/8. This includes
    rational conics and stays conservative for short intervals near a pole.
    """
    m = np.asarray(matrix, dtype=float).copy()
    mid = (lo + hi) / 2
    if m[2] @ [1, math.cos(mid), math.sin(mid)] < 0:
        m *= -1
    n0 = np.linalg.norm(m[:2, 0]) + np.linalg.norm(m[:2, 1]) + np.linalg.norm(m[:2, 2])
    n1 = np.linalg.norm(m[:2, 1]) + np.linalg.norm(m[:2, 2])
    d1 = abs(m[2, 1]) + abs(m[2, 2])

    def at(t: float) -> Array:
        p = m @ [1, math.cos(t), math.sin(t)]
        return p[:2] / p[2]

    stack = [(lo, hi, 0)]
    points = [at(lo)]
    while stack:
        a, b, level = stack.pop()
        minimum = _trig_min(m[2], a, b)
        if minimum <= 0:
            raise ValueError("conic crosses the camera plane; clip its parameter domain first")
        second = n1 / minimum + (2 * n1 * d1 + n0 * d1) / minimum**2
        second += 2 * n0 * d1**2 / minimum**3
        if (b - a) ** 2 * second / 8 <= tolerance:
            points.append(at(b))
        elif level >= 24 or len(points) + len(stack) > 65536:
            raise ValueError("perspective curve tolerance exceeds the subdivision budget")
        else:
            mid = (a + b) / 2
            stack.extend([(mid, b, level + 1), (a, mid, level + 1)])
    return np.array(points)


def circle_map(cam: PerspectiveCamera, center: Array, u: Array, v: Array) -> Array:
    """Homogeneous screen map of center + u cos(t) + v sin(t)."""
    h = cam._plane(center, u, v)
    return h[:, [2, 0, 1]]


def circle_runs(
    cam: PerspectiveCamera, center: Array, u: Array, v: Array, tolerance: float
) -> list[Array]:
    m = circle_map(cam, center, u, v)
    cuts = [0.0, *trig_roots(m[2, 0] - cam.near, m[2, 1], m[2, 2]), math.tau]
    out = []
    for a, b in itertools.pairwise(cuts):
        t = (a + b) / 2
        if m[2] @ [1, math.cos(t), math.sin(t)] >= cam.near:
            out.append(conic_arc(m, a, b, tolerance))
    return out


def circle_basis(axis: Array, radius: float) -> tuple[Array, Array]:
    u, v = basis_for(axis)
    return radius * u, radius * v


def sphere_ellipse(cam: PerspectiveCamera, center: Array, radius: float) -> tuple[Array, Array]:
    """Exact tangent-cone ellipse for a sphere wholly beyond the near plane."""
    side = (center - cam.origin) @ cam._screen.T
    z = float(cam._z([center])[0])
    # The tangent cone's axes are radial and transverse to the projected center.
    # Factoring z²-r² keeps a small radius out of a difference of large squares.
    depth = math.sqrt((z - radius) * (z + radius))
    length = math.hypot(*side)
    radial = side / length if length else np.array([1.0, 0.0])
    transverse = np.array([-radial[1], radial[0]])
    scale = cam._focal / depth
    minor = radius * scale
    major = minor * math.hypot(1, length / depth)
    return side * (scale * (z / depth)), np.column_stack((major * radial, minor * transverse))


def sphere_limb(cam: PerspectiveCamera, center: Array, radius: float, tol: float) -> list[Array]:
    toward = cam.eye - center
    distance = float(np.linalg.norm(toward))
    runs = []
    if distance > radius:
        normal = toward / distance
        limb = center + normal * radius**2 / distance
        r = radius * math.sqrt(1 - (radius / distance) ** 2)
        runs += circle_runs(cam, limb, *circle_basis(normal, r), tol)
    return runs


def sphere_outline(cam: PerspectiveCamera, center: Array, radius: float, tol: float) -> Array:
    runs = sphere_limb(cam, center, radius, tol)
    z = float(cam._z([center])[0])
    offset = cam.near - z
    if abs(offset) < radius:
        cut = center - offset * cam._view
        r = math.sqrt((radius - offset) * (radius + offset))
        m = circle_map(cam, cut, r * cam.right, r * cam.up)
        # This entire cut circle lies on the retained plane by construction.
        m[2] = (cam.near, 0, 0)
        runs.append(conic_arc(m, 0, math.tau, tol))
    return np.vstack(runs) if runs else np.empty((0, 2))


def nearest(roots: Sequence[Array], near: float) -> Array:
    values = np.stack(roots)
    values = np.where(values >= near * (1 - 1e-10), values, np.inf)
    return np.min(values, axis=0)


def sphere_hits(cam: PerspectiveCamera, center: Array, radius: float, xy: Array) -> Array:
    d = cam._rays(xy)
    w = cam.eye - center
    a, b = np.einsum("ij,ij->i", d, d), d @ w
    cross = np.cross(d, w)
    disc = a * radius**2 - np.einsum("ij,ij->i", cross, cross)
    root = np.sqrt(np.maximum(disc, 0))
    hit = nearest([(-b - root) / a, (-b + root) / a], cam.near)
    return np.where(disc >= 0, hit, np.inf)
