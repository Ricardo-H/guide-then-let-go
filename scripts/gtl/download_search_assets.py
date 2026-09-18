#!/usr/bin/env python3
"""Download and verify the public Search-QA assets declared by GTL."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_copy(source: Path, destination: Path) -> None:
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with source.open("rb") as src, temporary.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_concat(sources: list[Path], destination: Path) -> None:
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with temporary.open("wb") as dst:
            for source in sources:
                with source.open("rb") as src:
                    shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
            dst.flush()
            os.fsync(dst.fileno())
        expected = sum(path.stat().st_size for path in sources)
        if temporary.stat().st_size != expected:
            raise RuntimeError(f"incomplete concatenation for {destination}")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_gunzip(source: Path, destination: Path) -> None:
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with gzip.open(source, "rb") as src, temporary.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _write_receipt(root: Path, manifest: Path, outputs: list[Path]) -> None:
    receipt = root / "data" / ".gtl-search-assets.json"
    value = {
        "manifest": str(manifest.relative_to(root)),
        "files": {
            str(path.relative_to(root)): {
                "size": path.stat().st_size,
                "sha256": _sha256(path),
            }
            for path in outputs
        },
    }
    temporary = receipt.with_name(f".{receipt.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, receipt)


def _download_file(repo_id: str, revision: str, filename: str, repo_type: str, cache_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id=repo_id,
            revision=revision,
            filename=filename,
            repo_type=repo_type,
            cache_dir=cache_dir,
        )
    )


def _download_model(asset: dict, destination: Path, cache_dir: Path, force: bool) -> None:
    from huggingface_hub import snapshot_download

    if destination.is_dir() and (destination / "config.json").is_file() and not force:
        print(f"verified existing model: {destination}")
        return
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
            raise RuntimeError(f"model snapshot lacks config.json: {temporary}")
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("GTL_ROOT", Path.cwd())))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-qa", action="store_true")
    parser.add_argument("--skip-retrieval", action="store_true")
    parser.add_argument("--skip-model", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    manifest_path = (args.manifest or root / "scripts" / "gtl" / "assets_search.json").resolve()
    assets = json.loads(manifest_path.read_text(encoding="utf-8"))["assets"]
    cache_dir = Path(os.environ.get("HF_HOME", root / "cache" / "huggingface"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    if not args.skip_retrieval:
        index_asset = assets["wiki_18_index"]
        parts = [
            _download_file(index_asset["repo_id"], index_asset["revision"], name, "dataset", cache_dir)
            for name in index_asset["files"]
        ]
        index_output = root / index_asset["output"]
        if args.force or not index_output.is_file() or index_output.stat().st_size != sum(p.stat().st_size for p in parts):
            _atomic_concat(parts, index_output)
        outputs.append(index_output)

        corpus_asset = assets["wiki_18_corpus"]
        compressed = _download_file(
            corpus_asset["repo_id"], corpus_asset["revision"], corpus_asset["files"][0], "dataset", cache_dir
        )
        corpus_output = root / corpus_asset["output"]
        if args.force or not corpus_output.is_file() or corpus_output.stat().st_size == 0:
            _atomic_gunzip(compressed, corpus_output)
        outputs.append(corpus_output)

    if not args.skip_qa:
        qa = assets["search_qa_raw"]
        raw = {
            split: _download_file(qa["repo_id"], qa["revision"], f"{split}.parquet", "dataset", cache_dir)
            for split in ("train", "test")
        }
        from examples.data_preprocess.preprocess_search_r1_dataset import process_dataframe

        qa_dir = root / qa["output_dir"]
        qa_dir.mkdir(parents=True, exist_ok=True)
        for split, source in raw.items():
            destination = qa_dir / f"{split}.parquet"
            if args.force or not destination.is_file() or destination.stat().st_size == 0:
                process_dataframe(source, destination, split)
            outputs.append(destination)
        validation = qa_dir / "test_2048.parquet"
        if args.force or not validation.is_file() or validation.stat().st_size == 0:
            import pandas as pd

            frame = pd.read_parquet(qa_dir / "test.parquet").sample(n=2048, random_state=42).reset_index(drop=True)
            temporary = validation.with_name(f".{validation.name}.{os.getpid()}.tmp")
            frame.to_parquet(temporary, index=False)
            os.replace(temporary, validation)
        outputs.append(validation)

    if not args.skip_model:
        model = assets["e5_base_v2"]
        destination = root / model["output_dir"]
        _download_model(model, destination, cache_dir, args.force)
        outputs.extend(path for path in destination.rglob("*") if path.is_file())

    _write_receipt(root, manifest_path, outputs)
    print(f"Search-QA assets ready under {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
