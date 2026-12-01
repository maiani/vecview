"""Checked by ty alongside the package to pin the caller's drawing signatures."""

import svg

from vecview import Part, Scene
from vecview.animation import Track


def draw(scene: Scene, part: Part) -> None:
    radius = Track(lambda t: 1.0 + t)
    point = Track(lambda t: (t, 0.0, 0.0))
    caption = Track(lambda t: f"{t:.1f}")
    scene.sphere(0, point, radius)
    part.polyline(0, [(0.0, radius, 0.0), point])
    scene.text2d(0, 100, 50, caption)
    scene.text(0, point, [caption.map(lambda s: svg.TSpan(text=s))])
    scene.place(0, part, rotate=((0, 0, 1), radius))
    # A track supplying text is still a type error in a numeric argument.
    scene.sphere(0, point, caption)  # ty: ignore[invalid-argument-type]
