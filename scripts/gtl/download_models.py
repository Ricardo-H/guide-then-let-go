#!/usr/bin/env python3
"""Download the public model snapshots used as GTL students and teachers."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


MODEL_KEYS = {
    "qwen2.5-1.5b": "qwen2_5_1_5b_instruct",
    "qwen2.5-3b": "qwen2_5_3b_instruct",
    "qwen2.5-7b": "qwen2_5_7b_instruct",
    "qwen2.5-14b": "qwen2_5_14b_instruct",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(*MODEL_KEYS, "all"), default="all")
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("GTL_ROOT", Path.cwd())))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    from huggingface_hub import snapshot_download

    root = args.root.resolve()
    manifest_path = (args.manifest or root / "scripts" / "gtl" / "assets_models.json").resolve()
    assets = json.loads(manifest_path.read_text(encoding="utf-8"))["assets"]
    cache_dir = Path(os.environ.get("HF_HOME", root / "cache" / "huggingface"))
    selected = MODEL_KEYS if args.model == "all" else {args.model: MODEL_KEYS[args.model]}

    for name, key in selected.items():
        asset = assets[key]
        destination = root / asset["output_dir"]
        if destination.is_dir() and (destination / "config.json").is_file() and not args.force:
            print(f"verified existing model: {destination}")
            continue
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"remove or archive incomplete model path first: {destination}")
        temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
        try:
            snapshot_download(
                repo_id=asset["repo_id"],
                revision=asset["revision"],
                cache_dir=cache_dir,
                local_dir=temporary,
            )
            if not (temporary / "config.json").is_file():
                raise RuntimeError(f"downloaded model lacks config.json: {temporary}")
            os.replace(temporary, destination)
            print(f"downloaded {name}: {destination}")
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
