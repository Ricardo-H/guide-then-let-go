#!/usr/bin/env python3
"""Fetch RLVMR's ScienceWorld variation index for item-for-item eval comparison.

This project ships its own jar-derived variation index
(``agent_system/environments/env_package/sciworld/variations_idx/L{0,1,2}_idx.json``),
which is what every training run reads and what every measured ``p_T`` is
calibrated against.  Those files are generated locally by
``gen_variations_idx.py`` and are part of this repository.

RLVMR's own copy of the index is **not** redistributed here.  Its repository is
reported as NOASSERTION, so this script fetches it from upstream on demand
instead, under whatever terms upstream grants you, and verifies it byte-for-byte
against the digests recorded below.

You only need this to evaluate in ``ordering='rlvmr'`` mode
(``gtl_runner.cli.RLVMR_EVAL_COMPAT``), which reproduces RLVMR's Table 1
sample item for item.  Training never reads it.

    python scripts/gtl/download_rlvmr_index.py          # fetch and verify
    python scripts/gtl/download_rlvmr_index.py --check   # verify only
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

#: Repository Tencent/DigitalHuman, commit "RLVMR Initial commit" (2025-08-09).
#: Pinned to a commit rather than a branch so the bytes cannot move under us.
RLVMR_COMMIT = "84a8581d51233477b4411c08f661e02603368f68"
RLVMR_URL = (
    "https://raw.githubusercontent.com/Tencent/DigitalHuman/"
    f"{RLVMR_COMMIT}/RLVMR/code/agent_system/environments/env_package/sciworld/"
    "variations_idx/{name}"
)

#: Recorded at the commit pinned above.  A mismatch means upstream is not what this
#: project was verified against -- do not silently accept it.
EXPECTED_SHA256 = {
    "L0_idx.json": "151b8942dd58cba74d78115ea7a1cd5eb998cf9c112e51232cb1ef1c87630316",
    "L1_idx.json": "93b80b653eb67b0802f18c5edfcf11ada2e689eacf886051ad79f382c59b4b3e",
    "L2_idx.json": "6f96dd084dbc6d0de079d553d27473265e3f6851f279f91f64a5f23c1b277124",
}

DEST_DIR = (
    Path(__file__).resolve().parents[2]
    / "agent_system" / "environments" / "env_package" / "sciworld"
    / "variations_idx" / "rlvmr_reference"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fetch(name: str, destination: Path) -> None:
    url = RLVMR_URL.format(name=name)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            payload = response.read()
        temporary.write_bytes(payload)
        actual = _sha256(temporary)
        expected = EXPECTED_SHA256[name]
        if actual != expected:
            raise ValueError(
                f"{name}: sha256 mismatch\n  expected {expected}\n  actual   {actual}\n"
                f"  fetched from {url}\n"
                "Upstream content changed; this project was verified against the "
                "expected digest. Do not use the fetched copy."
            )
        # json.loads validates it is the payload we expect, not an HTML error page.
        parsed = json.loads(payload)
        if set(parsed) != {"train", "test"}:
            raise ValueError(f"{name}: expected keys 'train'/'test', got {sorted(parsed)}")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true",
                        help="verify already-present files; do not download")
    parser.add_argument("--dest", type=Path, default=DEST_DIR,
                        help=f"destination directory (default: {DEST_DIR})")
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
            "\nRLVMR reference index unavailable. Training is unaffected (it reads "
            "the jar-derived index); only ordering='rlvmr' evaluation needs this.",
            file=sys.stderr,
        )
        return 1
    print(f"\nRLVMR reference index ready in {args.dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
