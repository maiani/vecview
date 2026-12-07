"""Identify the render inputs of a static scene handled by the built-in engine."""

from __future__ import annotations

import hashlib
import marshal
from functools import cache
from importlib.metadata import version
from typing import Any

import numpy as np
import shapely
import svg

from vecview._cache_policy import renderer_identity
from vecview._face import Face
from vecview._types import Region
from vecview.rendering import DrawCall


@cache
def _renderer_version() -> tuple[str, ...]:
    from vecview import __version__

    return (
        "static-scene-v1",
        __version__,
        renderer_identity(),
        version("contourpy"),
        np.__version__,
        shapely.__version__,
        shapely.geos_version_string,
        version("svg.py"),
    )


def _value(value: Any) -> Any:
    """Encode only the data types used by the static drawing vocabulary."""
    kind = type(value)
    if value is None or kind in (bool, int, float, str):
        return value
    if kind is np.ndarray and value.dtype.kind in "biuf":
        return ("array", value.dtype.str, value.shape, value.strides, value.tobytes())
    if isinstance(value, np.generic) and value.dtype.kind in "biuf":
        return ("scalar", value.dtype.str, value.tobytes())
    if kind in (tuple, list, Face, DrawCall):
        return (kind.__name__, tuple(_value(item) for item in value))
    if kind is dict:
        # SVG attribute order is visible in the emitted bytes.
        return ("dict", tuple((_value(k), _value(v)) for k, v in value.items()))
    if kind is Region:
        return ("region", _value(value.exterior), _value(value.holes))
    if isinstance(value, svg.Element):
        # The document holds the element as its markup, so the markup identifies it.
        return ("svg", kind.__module__, kind.__qualname__, str(value))
    raise TypeError("scene contains an opaque render input")


def scene_key(*inputs: object) -> bytes | None:
    try:
        recipe = _value(inputs)
    except (TypeError, RecursionError):
        return None
    return hashlib.sha256(marshal.dumps((_renderer_version(), recipe), 2)).digest()
