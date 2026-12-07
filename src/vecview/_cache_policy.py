"""Context-local render policy and private disk-cache namespace."""

from __future__ import annotations

import hashlib
import os
import platform
import sys
from collections.abc import Generator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from functools import cache
from pathlib import Path
from typing import Literal

type Mode = Literal["use", "refresh", "off"]
# The innermost block's mode and directory; None for the directory when no
# block names one and SVG_CACHE_DIR=off leaves none to inherit.
_scope: ContextVar[tuple[Mode, Path | None] | None] = ContextVar(
    "vecview_render_cache", default=None
)


def _platform_root() -> Path:
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")


def settings() -> tuple[Mode, Path | None]:
    """The cache mode and directory in effect; the directory is None when off."""
    scoped = _scope.get()
    if scoped is None:
        value = os.environ.get("SVG_CACHE_DIR")
        if value == "off":
            return "off", None
        return "use", Path(value).expanduser() if value else _platform_root()
    mode, root = scoped
    return ("off", None) if mode == "off" or root is None else (mode, root)


@contextmanager
def render_cache(
    mode: Mode = "use", *, cache_dir: str | os.PathLike[str] | None = None
) -> Generator[None, None, None]:
    """Set how static scene renders inside this block use the disk cache.

    ``"use"`` reuses records and stores misses, ``"refresh"`` renders afresh
    and replaces the records, and ``"off"`` neither reads nor writes. Records
    go in the ``vecview`` folder of *cache_dir*; without one, the directory is
    the enclosing block's, else ``SVG_CACHE_DIR``, else the platform cache.
    With ``SVG_CACHE_DIR=off``, only a block that names a directory caches.
    """
    if mode not in ("use", "refresh", "off"):
        raise ValueError(f"unknown render cache mode: {mode!r}")
    if cache_dir is not None:
        root: Path | None = Path(cache_dir).expanduser()
    elif (scoped := _scope.get()) is not None:
        root = scoped[1]
    else:
        root = settings()[1]
    token = _scope.set((mode, root))
    try:
        yield
    finally:
        _scope.reset(token)


@cache
def renderer_identity() -> str:
    """Identify this installation, including unreleased renderer code and data."""
    digest = hashlib.sha256()
    package = Path(__file__).parent
    for path in sorted(package.rglob("*")):
        if "__pycache__" in path.parts or not path.is_file() or path.suffix in (".pyc", ".pyo"):
            continue
        digest.update(path.relative_to(package).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    digest.update(repr((sys.version, platform.system(), platform.machine())).encode())
    return digest.hexdigest()


def prune(root: Path, suffix: str) -> None:
    """Keep up to 256 MiB of completed records, evicting least recently used first."""
    with suppress(OSError):
        files = []
        for path in root.glob(f"*{suffix}"):
            if len(path.stem) == 64 and all(c in "0123456789abcdef" for c in path.stem):
                stat = path.stat()
                files.append((stat.st_mtime_ns, path, stat.st_size))
        total = sum(size for _, _, size in files)
        if total > 256 * 1024**2:
            for _, path, size in sorted(files):
                path.unlink(missing_ok=True)
                total -= size
                if total <= 224 * 1024**2:
                    break
