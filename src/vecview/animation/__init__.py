"""Animations: a scene that moves, exported as one self-playing SVG.

``Animation`` plays a scene whose drawing calls take ``Track`` values, read at
each frame, or any motion a frame callback can draw.  ``Track`` and the
interpolation helpers turn keyframes into values, and ``rotate`` and ``scale``
turn or grow a part about a pivot.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from vecview._elements import document_text
from vecview._numeric import finite_number as _number
from vecview._tracks import Track, hold, linear, smoothstep
from vecview.animation._svg import Breakdown, Stretch, render_animation
from vecview.animation._transforms import rotate, scale
from vecview.scene import Scene

if TYPE_CHECKING:
    import svg


class Animation:
    """A scene that moves, exported as sampled SVG frames.

    The motion is given either by a scene whose drawing calls take tracks --
    ``scene.sphere(1, orbit, 0.25)`` with ``orbit`` a ``Track`` -- read at each
    time by ``scene.at(t)``, or by a pure callback from seconds to a complete
    scene, so geometry, layers, styles and the active camera may change over
    time. The callback must return the same scene for a given time,
    independently of call order.

    Args:
        frame: A ``Scene`` holding tracks, or a pure callback from seconds in
            ``[0, duration]`` to a ``Scene``.
        duration: Finite positive cycle length in seconds.
        view_box: Fixed ``(min_x, min_y, width, height)`` in projected SVG units.
        fps: Positive requested sample rate; defaults to 30.
        repeat: Positive integer total cycle count, or ``None`` to loop forever.
        background: Constant background fill; ``None`` is transparent.

    Scene padding and backgrounds do not affect animation output. Frame scenes
    need an active camera when rendered. Invalid option types raise
    ``TypeError``; invalid values raise ``ValueError``.
    """

    def __init__(
        self,
        frame: Scene | Callable[[float], Scene],
        *,
        duration: float,
        view_box: tuple[float, float, float, float],
        fps: float = 30.0,
        repeat: int | None = 1,
        background: str | None = None,
    ) -> None:
        """Store a callback and export settings without evaluating ``frame``."""
        if isinstance(frame, Scene):
            frame = frame.at
        if not callable(frame):
            raise TypeError("frame must be callable")
        self.duration = _number(duration, "duration")
        self.fps = _number(fps, "fps")
        if self.duration <= 0:
            raise ValueError("duration must be positive")
        if self.fps <= 0:
            raise ValueError("fps must be positive")
        if isinstance(view_box, (str, bytes)):
            raise TypeError("view_box must contain four numbers")
        try:
            box = tuple(view_box)
        except TypeError as exc:
            raise TypeError("view_box must contain four numbers") from exc
        if len(box) != 4:
            raise ValueError("view_box must contain four numbers")
        x, y, width, height = (_number(v, "view_box coordinate") for v in box)
        if width <= 0 or height <= 0:
            raise ValueError("view_box width and height must be positive")
        if repeat is not None and (isinstance(repeat, bool) or not isinstance(repeat, int)):
            raise TypeError("repeat must be a positive integer or None")
        if repeat is not None and repeat <= 0:
            raise ValueError("repeat must be positive or None")
        if background is not None and not isinstance(background, str):
            raise TypeError("background must be a string or None")
        self._frame = frame
        self.view_box = (x, y, width, height)
        self.repeat = repeat
        self.background = background

    def frame(self, t: float) -> Scene:
        """Evaluate one cycle at exact seconds ``t`` in the closed interval.

        No wrapping, quantization, caching or mutation occurs. A non-finite or
        out-of-range time raises ``ValueError``; a non-Scene callback result
        raises ``TypeError``. Callback exceptions propagate.
        """
        seconds = _number(t, "time")
        if seconds < 0 or seconds > self.duration:
            raise ValueError(f"time must be in [0, {self.duration}]")
        result = self._frame(seconds)
        if not isinstance(result, Scene):
            raise TypeError(f"frame callback must return Scene, got {type(result).__name__}")
        return result

    def render(self) -> svg.SVG:
        """The animated document, as an inspectable SVG tree.

        Samples ``N = max(1, ceil(duration * fps))`` evenly spaced times per
        cycle, plus the exact frame at ``duration`` for finite playback, which
        is held once playback ends.  What every sample draws alike is written
        once, in place, and each distinct content of what changes once.
        """
        return self._encode()[0]

    def breakdown(self) -> Breakdown:
        """Where the animated file's bytes go, stretch by stretch in paint order.

        Each :class:`Stretch` is a run of the paint order the file stores
        together: its layers, how many elements a frame draws there, how many
        distinct contents are stored, and the bytes they take.  Printed, it
        gives the total, what is written once, and the heaviest stretches that
        change.  It renders the animation to find out, as :meth:`render` does.
        """
        stretches: list[Stretch] = []
        document, intervals = self._encode(stretches)
        return Breakdown(intervals, len(document_text(document)), tuple(stretches))

    def _encode(self, stretches: list[Stretch] | None = None) -> tuple[svg.SVG, int]:
        return render_animation(
            self.frame,
            duration=self.duration,
            view_box=self.view_box,
            fps=self.fps,
            repeat=self.repeat,
            background=self.background,
            stretches=stretches,
        )

    def to_svg_document(self) -> str:
        """Return the deterministic standalone SVG from :meth:`render`, crediting VecView."""
        return document_text(self.render())

    def save(self, path: str | Path) -> Path:
        """Write animated SVG as UTF-8 and return the output path."""
        out = Path(path)
        out.write_text(self.to_svg_document(), encoding="utf-8")
        return out


__all__ = [
    "Animation",
    "Breakdown",
    "Stretch",
    "Track",
    "hold",
    "linear",
    "rotate",
    "scale",
    "smoothstep",
]
