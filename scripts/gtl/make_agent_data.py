#!/usr/bin/env python3
"""Write the placeholder parquet files the trainer's dataloader expects.

The agentic environments (ALFWorld, WebShop, ScienceWorld) generate every prompt
at rollout time and score every episode themselves, so the ``data.train_files`` /
``data.val_files`` parquets carry no task content.  Their only job is to give
verl's ``RLHFDataset`` a row per episode slot: the row count bounds
``data.train_batch_size`` / ``data.val_batch_size``, and the ``prompt`` column is
an empty user turn that the chat template can tokenize.

Schema (matches what ``verl.utils.dataset.rl_dataset.RLHFDataset`` reads)::

    answer       string                       unused by the episode reward manager
    data_source  string  = "text"             routes to the environment reward path
    prompt       list<struct<role, content>>  one user turn, content ""
    ability      string  = "agent"
    extra_info   struct<split string, index int64>

Usage::

    python scripts/gtl/make_agent_data.py                  # 16 train / 128 test rows
    python scripts/gtl/make_agent_data.py --train-rows 32  # for --train-size 32

The train parquet needs at least ``--train-size`` rows and the test parquet at
least ``data.val_batch_size`` rows (128 covers every profile's eval protocol).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


DEFAULT_SUBPATH = Path("data") / "verl-agent" / "text"


def _table(split: str, rows: int) -> pa.Table:
    prompt_type = pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())]))
    extra_type = pa.struct([("split", pa.string()), ("index", pa.int64())])
    return pa.table(
        {
            "answer": pa.array([""] * rows, pa.string()),
            "data_source": pa.array(["text"] * rows, pa.string()),
            "prompt": pa.array([[{"role": "user", "content": ""}]] * rows, prompt_type),
            "ability": pa.array(["agent"] * rows, pa.string()),
            "extra_info": pa.array([{"split": split, "index": i} for i in range(rows)], extra_type),
        }
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("GTL_ROOT", Path.cwd())))
    parser.add_argument("--train-rows", type=int, default=16)
    parser.add_argument("--test-rows", type=int, default=128)
    parser.add_argument("--force", action="store_true", help="overwrite existing files")
    args = parser.parse_args()
    if args.train_rows < 1 or args.test_rows < 1:
        parser.error("row counts must be positive")

    out_dir = args.root.resolve() / DEFAULT_SUBPATH
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, split, rows in (("train.parquet", "train", args.train_rows), ("test.parquet", "test", args.test_rows)):
        path = out_dir / name
        if path.exists() and not args.force:
            print(f"exists, keeping: {path} ({pq.read_metadata(path).num_rows} rows)")
            continue
        pq.write_table(_table(split, rows), path)
        print(f"wrote {path} ({rows} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
