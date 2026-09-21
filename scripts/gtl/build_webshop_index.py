#!/usr/bin/env python3
"""Build WebShop's Lucene product index from the downloaded catalog.

WebShop searches its product catalog with Lucene, in process, one searcher per
Ray env worker.  The index is not redistributable and upstream publishes no
prebuilt copy, so it has to be built locally from the three JSON files you
download by hand (see the WebShop section of the top-level README):

    $WEBSHOP_DATA/items_shuffle_1000.json
    $WEBSHOP_DATA/items_ins_v2_1000.json
    $WEBSHOP_DATA/items_human_ins.json

Building locally is also the only way to be sure the index matches your
pyserini.  A Lucene index written by a different version opens without error and
then returns no hits, so every search comes back empty, the agent can never find
a product, and the reward is a clean zero -- indistinguishable from a method
that simply does not work.

Run this with the WebShop interpreter (it is the one that has pyserini), after
the catalog JSONs are in place:

    source scripts/gtl_env.sh
    ./conda-envs/webshop/bin/python scripts/gtl/build_webshop_index.py

Upstream's own ``search_engine/convert_product_file_format.py`` +
``run_indexing.sh`` do the same job, but they are written for a checkout-local
``data/`` directory and for an older ``load_products`` signature.  This script
is the supported path for this repository's layout.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from gtl_runner.paths import WEBSHOP_DATA, WEBSHOP_SEARCH_ENGINE  # noqa: E402

#: The vendored engine, whose ``load_products`` already does the catalog
#: cleaning and attribute merging that the documents must agree with.
WEBSHOP_PKG = REPO_ROOT / "agent_system/environments/env_package/webshop/webshop"

#: Every asset ``load_products`` opens.  ``items_human_ins.json`` is read
#: unconditionally even when ``human_goals`` is false, so it is required here
#: too, not optional.
CATALOG_FILES = (
    "items_shuffle_1000.json",
    "items_ins_v2_1000.json",
    "items_human_ins.json",
)

#: The runtime searches ``indexes_1k``; ``WebAgentTextEnv`` hardcodes the name.
INDEX_NAME = "indexes_1k"

#: Upstream slices the catalog to 1000 products for this index.
NUM_DOCUMENTS = 1000


def _load_products(data_root: Path):
    """Import the vendored engine with its asset paths pointed at ``data_root``.

    ``WebshopWorker.__init__`` rebinds the same three module-level constants at
    rollout time; doing it identically here is what keeps the documents in the
    index consistent with the products the env serves.
    """
    sys.path.insert(0, str(WEBSHOP_PKG))
    from web_agent_site import utils as webshop_utils

    webshop_utils.DEFAULT_FILE_PATH = str(data_root / "items_shuffle_1000.json")
    webshop_utils.DEFAULT_ATTR_PATH = str(data_root / "items_ins_v2_1000.json")
    webshop_utils.HUMAN_ATTR_PATH = str(data_root / "items_human_ins.json")

    from web_agent_site.engine import engine as webshop_engine

    # engine.py binds the paths at import time, so rebinding utils alone is not
    # enough -- the already-imported engine module keeps its own references.
    webshop_engine.DEFAULT_FILE_PATH = webshop_utils.DEFAULT_FILE_PATH
    webshop_engine.DEFAULT_ATTR_PATH = webshop_utils.DEFAULT_ATTR_PATH
    webshop_engine.HUMAN_ATTR_PATH = webshop_utils.HUMAN_ATTR_PATH

    products, *_ = webshop_engine.load_products(filepath=webshop_engine.DEFAULT_FILE_PATH)
    return products


def _to_document(product: dict) -> dict:
    """Render one product as a Lucene document, matching upstream's fields."""
    option_texts = []
    for option_name, option_contents in (product.get("options") or {}).items():
        option_texts.append(f"{option_name}: {', '.join(option_contents)}")
    bullet_points = product.get("BulletPoints") or [""]
    return {
        "id": product["asin"],
        "contents": " ".join(
            [
                product["Title"],
                product["Description"],
                bullet_points[0],
                ", and ".join(option_texts),
            ]
        ).lower(),
        "product": product,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=WEBSHOP_DATA,
                        help=f"directory holding the catalog JSONs (default: {WEBSHOP_DATA})")
    parser.add_argument("--index-root", type=Path, default=WEBSHOP_SEARCH_ENGINE,
                        help=f"directory to write {INDEX_NAME}/ into (default: {WEBSHOP_SEARCH_ENGINE})")
    parser.add_argument("--force", action="store_true",
                        help="rebuild even if an index is already present")
    args = parser.parse_args()

    missing = [name for name in CATALOG_FILES if not (args.data_root / name).is_file()]
    if missing:
        print(f"Missing WebShop catalog files in {args.data_root}: {', '.join(missing)}", file=sys.stderr)
        print("Download them first -- see the WebShop row of the Datasets table in README.md.", file=sys.stderr)
        return 1

    index_dir = args.index_root / INDEX_NAME
    if (index_dir / "segments_1").exists() and not args.force:
        print(f"Index already present at {index_dir}; pass --force to rebuild.")
        return 0

    try:
        import pyserini  # noqa: F401
    except ImportError:
        print("pyserini is not importable. Run this with the WebShop interpreter:", file=sys.stderr)
        print("  ./conda-envs/webshop/bin/python scripts/gtl/build_webshop_index.py", file=sys.stderr)
        return 1

    products = _load_products(args.data_root)
    documents = [_to_document(p) for p in products[:NUM_DOCUMENTS]]
    print(f"Prepared {len(documents)} documents from {len(products)} catalog entries.")

    args.index_root.mkdir(parents=True, exist_ok=True)
    # pyserini indexes a *directory* of jsonl files, so the collection lives in a
    # scratch dir -- only the finished index is worth keeping.
    with tempfile.TemporaryDirectory(dir=args.index_root) as scratch:
        collection = Path(scratch) / "resources"
        collection.mkdir()
        with (collection / "documents.jsonl").open("w") as handle:
            for document in documents:
                handle.write(json.dumps(document) + "\n")

        if index_dir.exists():
            shutil.rmtree(index_dir)
        command = [
            sys.executable, "-m", "pyserini.index.lucene",
            "--collection", "JsonCollection",
            "--input", str(collection),
            "--index", str(index_dir),
            "--generator", "DefaultLuceneDocumentGenerator",
            "--threads", "1",
            "--storePositions", "--storeDocvectors", "--storeRaw",
        ]
        print(f"Indexing into {index_dir} ...")
        result = subprocess.run(command, env={**os.environ, "JAVA_HOME": os.environ.get("JAVA_HOME", "")})
        if result.returncode != 0:
            print(f"pyserini indexing failed with exit code {result.returncode}", file=sys.stderr)
            return result.returncode

    if not (index_dir / "segments_1").exists():
        print(f"Indexing reported success but {index_dir}/segments_1 is absent", file=sys.stderr)
        return 1

    # An index built by a mismatched Lucene opens fine and returns nothing, so
    # prove the searcher this pyserini constructs can actually retrieve.
    from pyserini.search.lucene import LuceneSearcher

    hits = LuceneSearcher(str(index_dir)).search("shirt", k=5)
    if not hits:
        print(f"Index at {index_dir} returns no hits for a smoke query -- it is unusable.", file=sys.stderr)
        return 1

    print(f"Index ready: {index_dir} ({len(hits)} hits for the smoke query)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
