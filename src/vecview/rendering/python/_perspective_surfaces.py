"""Projected conic boundaries and analytic intersections of curved solids."""

from __future__ import annotations

import itertools
import math

import numpy as np

from vecview._types import Array
from vecview._vec import unit
from vecview.projections import PerspectiveCamera
from vecview.rendering.python._perspective import (
    circle_basis,
    circle_map,
    circle_runs,
    conic_arc,
    nearest,
    trig_roots,
)


def frustum_curves(
    cam: PerspectiveCamera, a: Array, b: Array, r0: float, r1: float, tolerance: float
) -> list[tuple[Array, int]]:
    """Boundary samples of the retained convex frustum, including its near cut.

    The convex hull of its retained end rims and near-plane section bounds the
    projected body. Each conic arc has a conservative screen-space chord bound.
    """
    axis = unit(b - a)
    length = float(np.linalg.norm(b - a))
    u, v = circle_basis(axis, 1.0)
    runs = [(p, 0) for p in circle_runs(cam, a, r0 * u, r0 * v, tolerance)]
    if r1 > 0:
        runs += [(p, 1) for p in circle_runs(cam, b, r1 * u, r1 * v, tolerance)]
    elif cam._z([b])[0] >= cam.near:
        runs.append((cam.project([b]), 1))
    slope = (r1 - r0) / length
    za = float(cam._z([a])[0])
    zd, zu, zv = (-float(cam._view @ w) for w in (axis, u, v))
    # Along a generator, t=(near-za-r0*z(e))/(zd+slope*z(e)).
    denom = np.array([zd, slope * zu, slope * zv])
    numerator = np.array([cam.near - za, -r0 * zu, -r0 * zv])
    cuts = sorted(
        {
            0.0,
            math.tau,
            *trig_roots(*denom),
            *trig_roots(*numerator),
            *trig_roots(*(numerator - length * denom)),
        }
    )
    for lo, hi in itertools.pairwise(cuts):
        mid = (lo + hi) / 2
        q = np.array([1.0, math.cos(mid), math.sin(mid)])
        divisor = float(denom @ q)
        if abs(divisor) < 1e-14:
            continue
        t = float(numerator @ q) / divisor
        if not 0 <= t <= length:
            continue
        if any(abs(denom @ [1, math.cos(t), math.sin(t)]) < 1e-13 for t in (lo, hi)):
            # A degenerate section along a generator: its endpoints already
            # lie on the retained end rims, and their hull contains the line.
            continue
        # Products of sine/cosine cancel, leaving a rational conic.
        w0 = a * zd + (cam.near - za) * axis
        coefficient = r0 * zd + slope * (cam.near - za)
        wu = (a * slope - r0 * axis) * zu + coefficient * u
        wv = (a * slope - r0 * axis) * zv + coefficient * v
        world = np.column_stack([w0, wu, wv]) - np.outer(cam.origin, denom)
        screen = cam._focal / cam.near * cam._screen @ world
        m = np.vstack([screen, denom])
        runs.append((conic_arc(m, lo, hi, tolerance), 2))
    return runs


def frustum_outline(
    cam: PerspectiveCamera, a: Array, b: Array, r0: float, r1: float, tolerance: float
) -> Array:
    runs = frustum_curves(cam, a, b, r0, r1, tolerance)
    return np.vstack([p for p, _ in runs]) if runs else np.empty((0, 2))


def frustum_hits(
    cam: PerspectiveCamera, a: Array, b: Array, r0: float, r1: float, xy: Array
) -> Array:
    """Nearest retained side or cap intersection, parameterized by forward z."""
    axis = unit(b - a)
    length = float(np.linalg.norm(b - a))
    slope = (r1 - r0) / length
    w, d = cam.eye - a, cam._rays(xy)
    h0, hd = float(w @ axis), d @ axis
    radial_w, radial_d = w - h0 * axis, d - hd[:, None] * axis
    start_radius, dr = r0 + slope * h0, slope * hd
    aa = np.einsum("ij,ij->i", radial_d, radial_d) - dr**2
    bb = radial_d @ radial_w - start_radius * dr
    cc = float(radial_w @ radial_w - start_radius**2)
    disc = bb**2 - aa * cc
    root = np.sqrt(np.maximum(disc, 0.0))
    roots = []
    for sign in (-1, 1):
        t = np.divide(-bb + sign * root, aa, out=np.full_like(aa, np.inf), where=abs(aa) > 1e-14)
        linear = np.divide(-cc, 2 * bb, out=np.full_like(bb, np.inf), where=abs(bb) > 1e-14)
        t = np.where(abs(aa) <= 1e-14, linear, t)
        h = h0 + np.where(np.isfinite(t), t, 0) * hd
        roots.append(np.where((disc >= -1e-12) & (h >= -1e-10) & (h <= length + 1e-10), t, np.inf))
    for h, radius in ((0.0, r0), (length, r1)):
        t = np.divide(h - h0, hd, out=np.full_like(hd, np.inf), where=abs(hd) > 1e-14)
        radial = radial_w + np.where(np.isfinite(t), t, 0)[:, None] * radial_d
        good = np.einsum("ij,ij->i", radial, radial) <= radius**2 * (1 + 1e-10)
        roots.append(np.where(good, t, np.inf))
    return nearest(roots, cam.near)


def end_outline(
    cam: PerspectiveCamera, center: Array, axis: Array, radius: float, tolerance: float
) -> Array:
    runs = circle_runs(cam, center, *circle_basis(axis, radius), tolerance)
    return np.vstack(runs) if runs else np.empty((0, 2))


def end_ellipse(
    cam: PerspectiveCamera, center: Array, axis: Array, radius: float
) -> tuple[Array, Array] | None:
    m = circle_map(cam, center, *circle_basis(axis, radius))[:, [1, 2, 0]]
    if abs(np.linalg.det(m)) < 1e-12:
        return None
    inverse = np.linalg.inv(m)
    conic = inverse.T @ np.diag([1.0, 1.0, -1.0]) @ inverse
    a, b, c = conic[:2, :2], conic[:2, 2], conic[2, 2]
    if np.trace(a) < 0:
        a, b, c = -a, -b, -c
    eig, vectors = np.linalg.eigh(a)
    if np.any(eig <= 0):
        return None
    xy = -np.linalg.solve(a, b)
    value = float(xy @ a @ xy - c)
    if value <= 0:
        return None
    return xy, vectors @ np.diag(np.sqrt(value / eig))
