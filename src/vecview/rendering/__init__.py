"""The interface between recorded scenes and render engines."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import chain
from typing import NamedTuple, Protocol

import svg

from vecview._elements import _check_unique_ids
from vecview._types import Array, Style
from vecview.camera import Camera

__all__ = ["DrawCall", "Drawing", "Projection", "RenderEngine"]


class DrawCall(NamedTuple):
    """One validated operation, with tracks sampled and part placements applied.

    Arguments, including arrays and user-supplied SVG, are borrowed read-only.
    Classes apply to each top-level element emitted by the operation.
    """

    method: str
    args: tuple[object, ...]
    kwargs: dict[str, Style]
    classes: tuple[str, ...]

    @property
    def grows_bounds(self) -> bool:
        """Whether the operation can contribute geometry to the fitted viewport."""
        if self.method in ("rect2d", "text2d"):
            return bool(self.args[-1])  # grow
        return self.method not in ("sort_by_depth", "add_def", "add")


@dataclass(frozen=True)
class Drawing:
    """SVG definitions and (layer, element) pairs in final paint order."""

    defs: Sequence[svg.Element]
    layers: Sequence[tuple[int, svg.Element]]

    def __post_init__(self) -> None:
        _check_unique_ids(chain(self.defs, (element for _, element in self.layers)))


class Projection(Protocol):
    """A frame whose bounds can be queried without resolving its paint order."""

    def bbox(self) -> tuple[Array, Array]:
        """Return screen-space low and high xy pairs (+inf and -inf when empty)."""
        ...

    def drawing(self) -> Drawing:
        """Resolve visibility and return the drawing, including for empty frames."""
        ...


class RenderEngine(Protocol):
    """Project one ordered batch of drawing calls under the resolved camera."""

    def project(
        self, camera: Camera, calls: Sequence[DrawCall], *, tolerance: float
    ) -> Projection: ...
