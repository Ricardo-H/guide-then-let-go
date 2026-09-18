#!/usr/bin/env python3
"""Measure a teacher checkpoint's p_T from its own training run.

``algorithm.gtl.teacher_score`` (p_T) is not a hyperparameter to tune -- it is
the teacher's measured mean ``episode/success_rate`` over the LAST N steps of
the run that produced the teacher checkpoint, under the same training protocol
the student will use.  It sets the zero point of the gate
``q_t = max(1 - p_S/p_T, 0)``: too low extinguishes distillation early, too
high keeps distilling from a teacher the student has already passed.

``episode/success_rate`` specifically, because that is the metric the student
side feeds to ``GTLSchedule.observe``; a gate comparing two different metrics
has no defined zero point.  In particular do NOT substitute an eval-panel
number -- that is a different model on a frozen panel.

Usage
-----
    # exact values, from the teacher run's offline W&B directory
    python scripts/gtl/teacher_score.py $WANDB_DIR/offline-run-<...>

    # 3-decimal values, from the teacher run's console log
    python scripts/gtl/teacher_score.py $GTL_LOG_ROOT/<...>/run.log

    # inspect the whole curve instead of just the tail mean
    python scripts/gtl/teacher_score.py <source> --dump

Feed the printed value to training either by registering it in
``gtl_runner/teacher_scores.py`` (preferred -- it records the provenance and
is then injected automatically) or by appending a
``++algorithm.gtl.teacher_score=<value>`` Hydra override to the train command.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

DEFAULT_METRIC = "episode/success_rate"
DEFAULT_STEPS = 5


def read_wandb(run_dir: str, metric: str) -> dict[int, float]:
    """Read {step: value} from an offline W&B run directory (full precision)."""
    from wandb.sdk.internal import datastore
    import wandb.proto.wandb_internal_pb2 as pb

    files = sorted(glob.glob(os.path.join(run_dir, "*.wandb")))
    if not files:
        sys.exit(f"no *.wandb datastore under {run_dir}")

    out: dict[int, float] = {}
    for path in files:
        store = datastore.DataStore()
        store.open_for_scan(path)
        while True:
            try:
                data = store.scan_data()
            except Exception:
                break
            if data is None:
                break
            record = pb.Record()
            record.ParseFromString(data)
            if record.WhichOneof("record_type") != "history":
                continue
            # wandb >=0.29 splits dotted keys into nested_key.
            row = {
                (item.key or ".".join(item.nested_key)): item.value_json
                for item in record.history.item
            }
            if metric not in row or "_step" not in row:
                continue
            try:
                out[int(json.loads(row["_step"]))] = float(json.loads(row[metric]))
            except (ValueError, json.JSONDecodeError):
                continue
    return out


def read_log(path: str, metric: str) -> dict[int, float]:
    """Read {step: value} from a run.log (values are rounded to 3 decimals)."""
    step_re = re.compile(r"step:(\d+)")
    metric_re = re.compile(re.escape(metric) + r":([0-9.]+)")
    out: dict[int, float] = {}
    with open(path, errors="replace") as handle:
        for line in handle:
            step_m, metric_m = step_re.search(line), metric_re.search(line)
            if step_m and metric_m:
                # A resumed run repeats steps; the last occurrence wins.
                out[int(step_m.group(1))] = float(metric_m.group(1))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", help="offline W&B run directory, or a run.log")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS,
                        help=f"how many trailing steps to average (default {DEFAULT_STEPS})")
    parser.add_argument("--metric", default=DEFAULT_METRIC,
                        help=f"metric to average (default {DEFAULT_METRIC})")
    parser.add_argument("--dump", action="store_true", help="print every step, not just the tail")
    args = parser.parse_args()

    if os.path.isdir(args.source):
        series, exact = read_wandb(args.source, args.metric), True
    elif os.path.isfile(args.source):
        series, exact = read_log(args.source, args.metric), False
    else:
        sys.exit(f"no such file or directory: {args.source}")

    if not series:
        sys.exit(f"no {args.metric} rows found in {args.source}")

    steps = sorted(series)
    if args.dump:
        for step in steps:
            print(f"step={step}\t{args.metric}={series[step]}")

    tail = steps[-args.steps:]
    if len(tail) < args.steps:
        print(f"WARNING: only {len(tail)} step(s) available, asked for {args.steps}", file=sys.stderr)
    value = sum(series[s] for s in tail) / len(tail)

    print(f"{args.metric} over steps {tail[0]}-{tail[-1]}: " + ", ".join(f"{series[s]}" for s in tail))
    print(f"teacher_score (p_T) = {value!r}")
    if not exact:
        print(
            "NOTE: a run.log keeps three decimals, so this is a rounded p_T. "
            "Prefer the offline W&B directory for the exact value.",
            file=sys.stderr,
        )
    print()
    print("Use it by registering the measurement with its provenance in")
    print("gtl_runner/teacher_scores.py (it is then injected automatically), or")
    print("append this Hydra override to a one-off train command:")
    print(f"  ++algorithm.gtl.teacher_score={value}")


if __name__ == "__main__":
    main()
