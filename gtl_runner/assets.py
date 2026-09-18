"""Runtime validation for portable GTL Search-QA assets."""

from __future__ import annotations

import argparse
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


def search_asset_paths(root: Path) -> dict[str, Path]:
    data_root = Path(os.environ.get("SEARCH_QA_DATA", root / "data" / "searchR1_processed_direct"))
    retrieval_root = Path(os.environ.get("SEARCH_R1_DATA", root / "data" / "searchR1"))
    return {
        "Search train data": data_root / "train.parquet",
        "Search validation data": data_root / "test_2048.parquet",
        "Search corpus": Path(os.environ.get("SEARCH_RETRIEVER_CORPUS", retrieval_root / "wiki-18.jsonl")),
        "Search FAISS index": Path(os.environ.get("SEARCH_RETRIEVER_INDEX", retrieval_root / "e5_Flat.index")),
        "Search retriever model": Path(
            os.environ.get("SEARCH_RETRIEVER_MODEL", root / "models" / "intfloat-e5-base-v2")
        ),
    }


def verify_search_assets(root: Path, *, allow_external: bool = False) -> dict[str, Path]:
    paths = search_asset_paths(root)
    for label, path in paths.items():
        require_asset(
            path,
            root,
            label,
            directory=label == "Search retriever model",
            allow_external=allow_external,
        )
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("GTL_ROOT", Path.cwd())))
    parser.add_argument("--allow-external-assets", action="store_true")
    args = parser.parse_args(argv)
    paths = verify_search_assets(
        args.root.resolve(),
        allow_external=external_assets_allowed(args.allow_external_assets),
    )
    for label, path in paths.items():
        print(f"{label}: {path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
