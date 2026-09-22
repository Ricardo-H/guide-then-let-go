#!/usr/bin/env python3
"""Fetch WebShop's product catalog, the three JSON files its engine loads.

Upstream WebShop distributes these through Google Drive links in its
``setup.sh``. Those links now return 404, so this script pulls a byte-for-byte
mirror instead and verifies every file against the digest this project was
measured against -- a mirror is only as trustworthy as its checksum.

    python scripts/gtl/download_webshop_data.py           # fetch and verify
    python scripts/gtl/download_webshop_data.py --check    # verify only

Run the Lucene index build afterwards; the index is derived from these files:

    ./conda-envs/webshop/bin/python scripts/gtl/build_webshop_index.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gtl_runner.paths import WEBSHOP_DATA  # noqa: E402

#: Mirror of the upstream Google Drive payload. Upstream's own links are dead,
#: so there is no first-party source left to prefer; the digests below are what
#: make this safe to depend on.
MIRROR_URL = (
    "https://huggingface.co/datasets/YWZBrandon/webshop-data/resolve/main/{name}"
)

#: Recorded from the copy every number in the paper was produced with. A
#: mismatch means the mirror is not what this project was verified against --
#: do not silently accept it.
EXPECTED_SHA256 = {
    "items_shuffle_1000.json": "30a4765c3a327af72d9a9a95a6b2486d516f0fa1d3ecd83681901ce82a21b269",
    "items_ins_v2_1000.json": "f88a36314a397b53b3d9c3fa5878e5f7b26d35019a51ec83fbedeca61a948f6f",
    "items_human_ins.json": "cf78667548a71786e1d9049c24b802e48e1084ad4bb021cae56ce1f6d96954a3",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fetch(name: str, destination: Path) -> None:
    url = MIRROR_URL.format(name=name)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=300) as response:
            payload = response.read()
        temporary.write_bytes(payload)
        actual = _sha256(temporary)
        expected = EXPECTED_SHA256[name]
        if actual != expected:
            raise ValueError(
                f"{name}: sha256 mismatch\n  expected {expected}\n  actual   {actual}\n"
                f"  fetched from {url}\n"
                "The mirror is not the payload this project was verified against. "
                "Do not use the fetched copy."
            )
        # Parse it: a redirect or an error page would otherwise land on disk
        # under the right name and only fail much later, inside a Ray worker.
        # The digest above is the real guarantee, so this only has to reject
        # things that are not the catalog at all -- the products file is a JSON
        # array, the two attribute files are objects keyed by ASIN.
        parsed = json.loads(payload)
        if not isinstance(parsed, (list, dict)) or not parsed:
            raise ValueError(f"{name}: not a non-empty JSON array or object")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true",
                        help="verify already-present files; do not download")
    parser.add_argument("--dest", type=Path, default=WEBSHOP_DATA,
                        help=f"destination directory (default: {WEBSHOP_DATA})")
    args = parser.parse_args()

    failed = False
    for name, expected in sorted(EXPECTED_SHA256.items()):
        destination = args.dest / name
        if destination.exists():
            actual = _sha256(destination)
            if actual == expected:
                print(f"{name}: present and verified")
            else:
                print(f"{name}: SHA256 MISMATCH (expected {expected}, got {actual})")
                failed = True
            continue
        if args.check:
            print(f"{name}: MISSING ({destination})")
            failed = True
            continue
        try:
            _fetch(name, destination)
        except (urllib.error.URLError, ValueError, OSError) as exc:
            print(f"{name}: FAILED -- {exc}")
            failed = True
        else:
            print(f"{name}: downloaded and verified -> {destination}")

    if failed:
        print(
            "\nWebShop catalog unavailable. ALFWorld and ScienceWorld are unaffected; "
            "only WebShop training and evaluation need these files.",
            file=sys.stderr,
        )
        return 1
    print(f"\nWebShop catalog ready in {args.dest}")
    print("Next: ./conda-envs/webshop/bin/python scripts/gtl/build_webshop_index.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
