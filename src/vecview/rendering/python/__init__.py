"""Project recorded operations with VecView's Python canvases."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from vecview.camera import Camera
from vecview.projections import PerspectiveCamera
from vecview.rendering import DrawCall, Projection

__all__ = ["PythonEngine"]


class PythonEngine:
    """VecView's default render engine for parallel and perspective cameras."""

    def project(self, camera: Camera, calls: Sequence[DrawCall], *, tolerance: float) -> Projection:
        """Replay a frame onto a fresh canvas; only the drawing needs depth sorting."""
        if isinstance(camera, PerspectiveCamera):
            from vecview.rendering.python._perspective_solids import _PerspectiveSolidCanvas

            canvas = _PerspectiveSolidCanvas(camera, tolerance)
        else:
            from vecview.rendering.python._solids import _SolidCanvas

            canvas = _SolidCanvas(camera)
        for method, args, kwargs, classes in calls:
            canvas.classes = classes
            getattr(canvas, method)(*args, **kwargs)
        if isinstance(camera, PerspectiveCamera):
            if canvas.is_empty and any(call.grows_bounds for call in calls):
                canvas._grow(np.array([[0.0, 0.0], [1.0, 1.0]]))
            if not canvas.is_empty:
                lo, hi = canvas.bbox()
                canvas._grow(np.array([lo, np.maximum(hi, lo + 0.1)]))
        return canvas
