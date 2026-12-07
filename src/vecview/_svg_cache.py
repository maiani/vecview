"""Store the exact standalone SVG that a static scene produced."""

import hashlib
import os
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile

from vecview._cache_policy import Mode, prune


def document(root: Path, mode: Mode, key: bytes, render: Callable[[], str]) -> str:
    path = root / "vecview" / (key.hex() + ".svg")
    marker = b"\n<?vecview-cache-v1 "
    if mode == "use":
        try:
            body, sep, checksum = path.read_bytes().rpartition(marker)
            if sep and checksum == hashlib.sha256(key + body).hexdigest().encode() + b"?>":
                value = body.decode()
                with suppress(OSError):
                    os.utime(path, None)
                return value
        except (OSError, UnicodeError):
            pass
    value = render()
    body = value.encode()
    with suppress(OSError):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = NamedTemporaryFile(dir=path.parent, delete=False)
        temporary = Path(tmp.name)
        try:
            with tmp:
                tmp.write(body)
                tmp.write(marker + hashlib.sha256(key + body).hexdigest().encode() + b"?>")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        prune(path.parent, ".svg")
    return value
