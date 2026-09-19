"""Runtime validation for portable GTL assets (student, teacher, data)."""

from __future__ import annotations

import os
import sys
from pathlib import Path


_TRUE_VALUES = {"1", "true", "yes", "on"}


def external_assets_allowed(explicit: bool = False) -> bool:
    return explicit or os.environ.get("GTL_ALLOW_EXTERNAL_ASSETS", "").lower() in _TRUE_VALUES


def inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def require_asset(path: Path, root: Path, label: str, *, directory: bool = False, allow_external: bool = False) -> None:
    valid = path.is_dir() if directory else path.is_file()
    if not valid:
        kind = "directory" if directory else "file"
        raise ValueError(f"{label} {kind} missing: {path}")
    if inside(path, root):
        return
    if allow_external:
        print(f"[assets] explicit external asset: {label}={path.resolve()}", file=sys.stderr)
        return
    raise ValueError(
        f"{label} resolves outside GTL_ROOT ({root}): {path} -> {path.resolve()}; "
        "copy it into the repository workspace or explicitly pass --allow-external-assets"
    )
