"""Lightweight train/eval command builder for ALFWorld and WebShop.

The CLI composes four layers of Hydra overrides, applied in this order so that
each later layer may override an earlier one (Hydra last-wins):

1. ``BASE_OVERRIDES`` -- universal, method- and dataset-invariant flags.
2. ``DatasetProfile.train_overrides`` -- canonical legacy 8-GPU parameters
   (per-GPU micro-batches, tensor-parallel size, GPU memory utilisation, ref
   offload, max response length).  Applied for both train and eval so the
   rollout stack is identical.
3. ``Method.overrides`` and ``Method.kl_overrides`` -- the method identity
   (advantage schedule and the explicit KL configuration).  The CLI never sets
   ``use_kl_loss`` or ``kl_loss_*`` itself; KL is method-specific.
4. User overrides (``args.override``) -- preserved only when explicitly
   represented on the command line, applied last so they win.

For evaluation the CLI expands the canonical grid
``env_seeds x rollout_seeds x splits`` (see :class:`gtl_runner.profiles.EvalGrid`)
into one independent validation process per cell, then aggregates the cells.
``env_seed`` seeds environment workers; ``rollout_seed`` seeds the rollout
generation engine; ``split`` selects the validation partition.  Failed cells
are preserved in the summary and excluded only from the mean.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import re
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from gtl_runner.methods import METHODS, get_method
from gtl_runner.profiles import (
    ACTION_PROFILES,
    DATASET_PROFILES,
    EvalGrid,
    get_profile,
)


# Workspace layout lives in gtl_runner.paths, which mirrors the exports in
# ``scripts/gtl_env.sh``.  Re-exported here because the module-level names are
# part of this module's surface (tests and sibling scripts import them).
from gtl_runner.paths import (  # noqa: E402
    GTL_ROOT,
    ALFWORLD_DATA,
    CKPT_ROOT,
    EVALUATION_ROOT,
    LEGACY_CKPT_ROOT,
    LOG_ROOT,
    TRAJECTORY_ROOT,
    WEBSHOP_DATA,
    WEBSHOP_SEARCH_ENGINE,
)


# Universal, method- and dataset-invariant Hydra overrides.  Dataset-specific
# values (max_response_length, tensor_model_parallel_size, gpu_memory_utilisation,
# per-GPU micro-batches, gamma, eval split, env flags) and method-specific KL
# live in the profile/method, not here.  ``truncation=left`` and
# ``env.history_length=2`` are the stable legacy resolved values shared by every
# dataset, so they are universal here rather than duplicated per profile.
BASE_OVERRIDES: tuple[str, ...] = (
    "algorithm.adv_estimator=grpo",
    # Group mean/std are taken over EVERY flattened row, so no row is normalized
    # against statistics it is not part of.  With ``false`` the population is
    # de-duplicated to one row per (uid, traj_uid) while normalization still runs
    # over all rows (core_algos.py), leaving later-turn rows outside the
    # population they are normalized against.
    "algorithm.compute_mean_std_cross_steps=true",
    "data.filter_overlong_prompts=true",
    "data.truncation=left",
    "data.return_raw_chat=true",
    "+data.apply_chat_template_kwargs.enable_thinking=false",
    # The agent-system rollout drives every turn itself and never emits
    # ``loss_mask``; verl materializes it from ``response_mask``, so the two
    # branches of the advantage/loss mask are the same tensor here and this flag
    # is inert on this stack.  Pinned explicitly rather than left at a config
    # default that might drift.
    "actor_rollout_ref.rollout.multi_turn.enable=false",
    "actor_rollout_ref.actor.optim.lr=1e-6",
    "actor_rollout_ref.model.use_remove_padding=true",
    "actor_rollout_ref.model.enable_gradient_checkpointing=true",
    "actor_rollout_ref.actor.fsdp_config.param_offload=false",
    "actor_rollout_ref.actor.fsdp_config.optimizer_offload=false",
    "actor_rollout_ref.rollout.name=vllm",
    "actor_rollout_ref.rollout.enable_chunked_prefill=false",
    "actor_rollout_ref.rollout.val_kwargs.temperature=0.4",
    "actor_rollout_ref.rollout.val_kwargs.do_sample=true",
    "actor_rollout_ref.actor.use_invalid_action_penalty=true",
    "actor_rollout_ref.actor.invalid_action_penalty_coef=0.1",
    "env.history_length=2",
    # Shared across methods: no method uses KL-in-reward; the OPD/GTL divergence
    # is in the advantage/loss, and GRPO uses an actor KL loss (see methods.py).
    "algorithm.use_kl_in_reward=false",
    "env.resources_per_worker.num_cpus=0.1",
    "trainer.nnodes=1",
    "trainer.ray_wait_register_center_timeout=600",
)

#: ScienceWorld eval protocol. RLVMR ships no eval entry point: its published
#: ScienceWorld numbers are the ``val/success_rate`` readings of its own training
#: run, and reproducing one item for item needs their variation-index ordering and
#: their per-worker draw (see ``sciworld/envs.py``, ``rlvmr_variation_draw``).
RLVMR_EVAL_COMPAT = True
#: Which of their validation passes to reproduce. They re-draw the eval set every
#: pass (their pass 1 and pass 31 overlap by 8/128), so the pass number is part of
#: the sample's identity. ``test_freq=5`` + ``val_before_train=true`` + 150 steps
#: puts their val on steps 0,5,...,150 = 31 passes, so step 150 is pass 31. Sweep
#: with ``--override env.sciworld.rlvmr_val_pass=<n>`` to recover their whole val
#: trajectory, which also measures what a best-over-31 checkpoint choice is worth.
RLVMR_VAL_PASS = 31

_SPLIT_SLUG = {
    # ALFWorld's own labels: the environment consumes these strings directly and
    # maps them onto json_2.1.1/valid_seen and valid_unseen.
    "eval_in_distribution": "id",
    "eval_out_of_distribution": "ood",
    # ScienceWorld's labels are ours to name (see SCIWORLD_EVAL_LEVELS in
    # env_manager); keep the label as its own slug so the evaluations/ tree reads
    # the same as --splits.
    "seen": "seen",
    "unseen": "unseen",
    "unseen_task": "unseen_task",
    "default": "default",
}


def _slug(path: str | None) -> str:
    if path is None:
        return "none"
    name = Path(path.rstrip("/")).name.lower()
    return re.sub(r"[^a-z0-9._-]+", "-", name).strip("-") or "model"


_RUN_ID_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _timestamp(value: datetime | None = None) -> str:
    return (value or _utc_now()).isoformat(timespec="seconds").replace("+00:00", "Z")


def _default_run_id(command: str, seed: int, now: datetime | None = None) -> str:
    stamp = (now or _utc_now()).strftime("%Y%m%dT%H%M%SZ")
    host = "host"
    return f"{command}-{stamp}-s{seed}-{host}"


def _resolve_run_id(args: argparse.Namespace) -> str:
    run_id = args.run_id or _default_run_id(args.command, args.seed)
    if not _RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError(
            "--run-id must contain only letters, digits, dots, underscores, and hyphens"
        )
    return run_id


def _split_slug(split: str | None) -> str:
    if split is None:
        return "all"
    return _SPLIT_SLUG.get(split, re.sub(r"[^a-z0-9._-]+", "-", split.lower()).strip("-") or "split")


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _has_content(path: Path) -> bool:
    return path.is_dir() and any(path.iterdir())


def _require_output_path(path: Path, root: Path | None = None) -> None:
    root = GTL_ROOT if root is None else root
    if not _inside(path, root):
        raise ValueError(f"persistent output must be inside {root}: {path}")


def _wandb_mode(requested: str) -> str:
    if requested == "disabled":
        return "disabled"
    if requested == "offline":
        return "offline"
    if not os.environ.get("WANDB_API_KEY"):
        print("[W&B] API key unavailable; falling back to offline mode.", file=sys.stderr)
        return "offline"
    return "online"


def _parse_int_list(value: str | None) -> tuple[int, ...] | None:
    if value is None:
        return None
    items = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not items:
        raise ValueError("empty seed/split list")
    return tuple(items)


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", choices=DATASET_PROFILES)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--student")
    parser.add_argument("--teacher")
    parser.add_argument(
        "--teacher-score", type=float, default=None,
        help="measured p_T: the teacher run's mean episode/success_rate over its "
             "last five training steps (scripts/gtl/teacher_score.py).  Required "
             "by methods that gate on the outcome gap; not a tunable.",
    )
    parser.add_argument("--seed", type=int, default=0)
    # Distinct evaluation axes (Phase 5).  When omitted, the canonical grid for
    # the dataset is used.
    parser.add_argument("--env-seeds", default=None, help="comma-separated environment seeds")
    parser.add_argument("--rollout-seeds", default=None, help="comma-separated rollout/generation seeds")
    parser.add_argument("--splits", default=None, help="comma-separated evaluation splits")
    parser.add_argument(
        "--eval-seeds", default=None,
        help="deprecated alias for --env-seeds (comma-separated environment seeds)",
    )
    parser.add_argument("--checkpoint")
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--train-size", type=int, default=None,
                        help="training batch size (default: dataset profile)")
    parser.add_argument("--val-size", type=int, default=None,
                        help="training-time validation batch size (default: dataset profile)")
    parser.add_argument("--val-micro-batch-size", type=int, default=None,
                        help="validation microbatch chunk size (default: dataset profile)")
    parser.add_argument("--save-freq", type=int, default=None,
                        help="checkpoint frequency (default: dataset profile)")
    parser.add_argument("--test-freq", type=int, default=None,
                        help="validation frequency (default: dataset profile)")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--wandb", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--run-id",
        help="stable run identifier; defaults to a UTC launch timestamp and is required with --resume",
    )
    parser.add_argument("--skip-preflight", action="store_true",
                        help="skip strict preflight filesystem checks")
    parser.add_argument(
        "--allow-external-assets",
        action="store_true",
        help="explicitly allow model/data assets that resolve outside GTL_ROOT",
    )
    # A single positional (nargs="*") collects Hydra overrides; argparse cannot
    # intermix a fixed positional and a nargs="*" positional with optionals, so
    # overrides live on each subcommand rather than alongside a `command` one.
    parser.add_argument("override", nargs="*", help="additional Hydra overrides")


def _base_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    _add_common_args(sub.add_parser("train"))
    _add_common_args(sub.add_parser("eval"))
    sub.add_parser("methods")
    return parser


def _require_common(args: argparse.Namespace) -> None:
    missing = [name for name in ("dataset", "method", "student") if not getattr(args, name)]
    if missing:
        raise ValueError("missing required options: " + ", ".join(f"--{name}" for name in missing))
    profile = get_profile(args.dataset) if args.dataset else None
    train_size = args.train_size if args.train_size is not None else profile.train_size
    if args.command == "train" and train_size % args.gpus:
        raise ValueError(
            f"--train-size ({train_size}) must be divisible by --gpus ({args.gpus})"
        )
    if args.command == "eval" and not args.checkpoint:
        raise ValueError("evaluation requires --checkpoint")
    method = get_method(args.method)
    if args.command == "train" and method.needs_teacher and not args.teacher:
        raise ValueError(f"method {args.method} requires --teacher for training")
    if args.command == "train" and not method.trainable:
        raise ValueError("prompt_only is evaluation-only")
    if args.teacher_score is not None:
        if not (args.command == "train" and _gates_on_teacher_score(method)):
            raise ValueError(
                f"--teacher-score is only read by training runs whose method gates "
                f"on the outcome gap; {args.method} {args.command} ignores it.  A "
                "silently unused p_T is worse than none, so this is an error."
            )
        if not 0 < args.teacher_score <= 1:
            raise ValueError(
                f"--teacher-score must be in (0, 1], got {args.teacher_score}"
            )
    if args.command == "eval" and args.val_size is not None:
        raise ValueError(
            "--val-size is ignored by eval; the evaluation batch size is set by the "
            "dataset profile (--val-micro-batch-size to override for a specific run)"
        )
    if args.resume and not args.run_id:
        raise ValueError("--resume requires the existing --run-id")


def _identity(args: argparse.Namespace) -> Path:
    return Path(args.dataset) / args.method / _slug(args.student) / f"teacher-{_slug(args.teacher)}"


def _model_for_eval(args: argparse.Namespace) -> str:
    return args.checkpoint if args.command == "eval" else args.student


def _paths(
    args: argparse.Namespace, env_seed: int, rollout_seed: int, split: str | None
) -> tuple[Path, Path, Path]:
    identity = _identity(args)
    run_id = args.run_id
    if not run_id:
        raise ValueError("run ID has not been resolved")
    ckpt_dir = CKPT_ROOT / identity / run_id
    ckpt_root = CKPT_ROOT
    if args.resume and not _has_content(ckpt_dir) and _has_content(LEGACY_CKPT_ROOT / identity / run_id):
        # A run started before the CKPT_ROOT split still has its steps under the
        # old root.  Resuming into the new (empty) path would silently restart
        # from step 0, so follow the checkpoints instead of the default.
        ckpt_dir = LEGACY_CKPT_ROOT / identity / run_id
        ckpt_root = LEGACY_CKPT_ROOT
        print(f"[paths] resuming from the pre-split checkpoint root: {ckpt_dir}", file=sys.stderr)
    if args.command == "eval":
        output_dir = (
            EVALUATION_ROOT / identity / run_id
            / f"env-{env_seed}" / f"rollout-{rollout_seed}" / _split_slug(split)
        )
        trajectory_dir = output_dir / "trajectories"
    else:
        output_dir = LOG_ROOT / identity / run_id
        trajectory_dir = TRAJECTORY_ROOT / identity / run_id
    _require_output_path(ckpt_dir, ckpt_root)
    for path in (output_dir, trajectory_dir):
        _require_output_path(path)
    return ckpt_dir, output_dir, trajectory_dir


def _gates_on_teacher_score(method) -> bool:
    """Does this method read ``algorithm.gtl.teacher_score``?"""
    return any(o.startswith("+algorithm.gtl.enable=true") for o in method.overrides)


def _teacher_score(args: argparse.Namespace) -> float:
    """Measured success rate of this (dataset, teacher) pair, supplied per run.

    Refuses to guess.  An unsupplied p_T is a hard error rather than a silent
    default, because a wrong ``teacher_score`` does not crash -- it quietly
    mis-scales the KD dose for the whole run and is only visible by replaying
    the controller afterwards.  It is a property of the teacher checkpoint you
    happen to be distilling from, so there is no value this repository could
    ship that would be right for yours.
    """
    if args.teacher_score is None:
        raise ValueError(
            f"method {args.method} requires --teacher-score.\n"
            "teacher_score (p_T) is the teacher's mean episode/success_rate over "
            "its last five training steps, NOT a tunable hyperparameter: it sets "
            "the zero point of the gate q_t = max(1 - p_S,t / p_T, 0), so "
            "under-setting it silently cuts the KD dose.  Measure it from the "
            "teacher run with\n"
            "  python scripts/gtl/teacher_score.py <wandb-run-dir|run.log>\n"
            "and pass it as --teacher-score <value>, or override Hydra directly "
            "with ++algorithm.gtl.teacher_score=<value>."
        )
    return args.teacher_score


def _promote_append_overrides(cmd: list[str], overrides: list[str]) -> list[str]:
    """Rewrite user ``+key=v`` to ``++key=v`` when the managed command already appends ``key``.

    Method registries add their own keys with ``+`` (e.g. ``+algorithm.gtl.teacher_score``).
    A user override that also uses ``+`` then makes Hydra abort with "An item is already at
    '<key>'", because ``+`` means *append a new key*.  ``++`` means append-or-override, which
    is what the user meant.  Managed defaults still lose to the user override (last wins).
    """
    appended = {entry[1:].split("=", 1)[0] for entry in cmd if entry.startswith("+") and not entry.startswith("++")}
    promoted = []
    for override in overrides:
        if override.startswith("+") and not override.startswith("++"):
            key = override[1:].split("=", 1)[0]
            if key in appended:
                override = "+" + override
        promoted.append(override)
    return promoted


def _build_command(
    args: argparse.Namespace, env_seed: int, rollout_seed: int = 0, split: str | None = None
) -> tuple[list[str], dict]:
    # Resolve a stable run identity lazily so direct callers (and tests) that
    # skip main() still get a deterministic, non-overwriting layout.
    if not getattr(args, "run_id", None):
        args.run_id = _resolve_run_id(args)
    if not getattr(args, "started_at", None):
        args.started_at = _timestamp()
    method = get_method(args.method)
    profile = get_profile(args.dataset)
    if args.command == "eval":
        trainer_module = "verl.trainer.main_ppo"
        needs_teacher = False
        if split is None:
            split = profile.eval_splits[0]
    else:
        trainer_module = method.trainer_module
        needs_teacher = method.needs_teacher

    ckpt_dir, output_dir, trajectory_dir = _paths(args, env_seed, rollout_seed, split)
    model_path = _model_for_eval(args)
    data_root = GTL_ROOT / "data" / profile.data_subpath
    wandb_mode = _wandb_mode(args.wandb)

    train_size = args.train_size if args.train_size is not None else profile.train_size
    configured_val_size = args.val_size if args.val_size is not None else profile.val_size
    save_freq = args.save_freq if args.save_freq is not None else profile.save_freq
    test_freq = args.test_freq if args.test_freq is not None else profile.test_freq
    if args.command == "eval":
        val_batch_size = _val_batch_size(args, profile)
    else:
        val_batch_size = configured_val_size

    experiment_name = f"{args.method}-{_slug(model_path)}-s{args.seed}"
    if args.command == "eval":
        experiment_name += f"-e{env_seed}-r{rollout_seed}-{_split_slug(split)}"

    cmd = [sys.executable, "-m", trainer_module]
    cmd.extend(BASE_OVERRIDES)
    cmd.extend((
        f"data.train_files={data_root / profile.train_file}",
        f"data.val_files={data_root / profile.val_file}",
        f"data.train_batch_size={train_size}",
        f"data.val_batch_size={val_batch_size}",
        f"data.max_prompt_length={profile.max_prompt_length}",
        f"data.max_response_length={profile.max_response_length}",
        f"actor_rollout_ref.model.path={model_path}",
        f"env.env_name={profile.env_name}",
        f"env.seed={env_seed}",
        f"env.max_steps={profile.max_steps}",
        f"env.history_length={profile.history_length}",
        f"env.rollout.n={args.group_size}",
        f"trainer.project_name="
        f"{profile.eval_project if args.command == 'eval' else profile.project}",
        f"trainer.experiment_name={experiment_name}",
        f"trainer.n_gpus_per_node={args.gpus}",
        f"trainer.default_local_dir={ckpt_dir}",
        f"+trainer.trajectory_data_dir={trajectory_dir}",
        f"+trainer.trajectory_context.dataset={args.dataset}",
        f"+trainer.trajectory_context.method={args.method}",
        f"+trainer.trajectory_context.student={args.student}",
        f"+trainer.trajectory_context.teacher={args.teacher or 'none'}",
        f"+trainer.trajectory_context.train_seed={args.seed}",
        f"+trainer.trajectory_context.env_seed={env_seed}",
        f"+trainer.trajectory_context.rollout_seed={rollout_seed}",
        f"+trainer.trajectory_context.split={split or 'train'}",
        f"+trainer.evaluation_output_dir={output_dir}",
    ))
    # Dataset 8-GPU overrides (applied for train and eval).
    cmd.extend(profile.train_overrides)
    if args.dataset == "sciworld":
        # ScienceWorld enforces its own step budget inside the JVM.  It stays
        # STRICTLY ABOVE env.max_steps so the rollout loop, not the JVM, does the
        # truncation.  RLVMR leaves this at the ScienceWorld default of 100 with
        # max_steps=30.  Derived here rather than hard-coded in train_overrides so
        # it tracks the profile, and appended before user overrides so theirs wins.
        cmd.append(f"env.sciworld.env_step_limit={profile.env_step_limit}")
    # Method identity (advantage schedule + explicit KL) is training-only; eval
    # (val_only) is method-agnostic: it generates and scores without an actor
    # update, so the advantage schedule and actor KL are not applied.
    if args.command == "train":
        cmd.extend(method.overrides)
        cmd.extend(method.kl_overrides)
        # teacher_score is a property of the teacher being distilled from, not a
        # method constant: it sets the zero point of the gate
        # q_t = max(1 - p_S,t / p_T, 0).  Appended with "+" like the rest of the
        # gtl.* keys, so _promote_append_overrides still lets a user "+"/"++"
        # override win.
        if _gates_on_teacher_score(method):
            explicit = [
                o for o in args.override
                if o.lstrip("+").startswith("algorithm.gtl.teacher_score=")
            ]
            # An explicit user override wins anyway (last-wins), so don't demand
            # --teacher-score for a run that is not going to use it.
            if not explicit:
                cmd.append(f"+algorithm.gtl.teacher_score={_teacher_score(args)}")

    if args.command == "train" and needs_teacher:
        cmd.extend((
            f"+actor_rollout_ref.ref.model.path={args.teacher}",
            "actor_rollout_ref.ref.fsdp_config.param_offload=true",
        ))

    if args.command == "eval":
        # Distinct rollout/generation seed (re-seeds the vLLM engine for this
        # process).  Meaningful because eval samples (do_sample=true).
        cmd.append(f"+actor_rollout_ref.rollout.seed={rollout_seed}")
        split_override = profile.split_override(split)
        if split_override is not None:
            cmd.append(split_override)
        if args.dataset == "sciworld":
            # The managed eval defaults to RLVMR's protocol: their index ordering
            # (ours is set-equal but not order-equal, and the draw is by position)
            # and their per-worker draw, reproducing the exact 128 variations their
            # step-150 validation pass scored.
            #
            # Emitted here, in the eval-only block, so training keeps our ordering
            # and our per-group draw; their per-worker draw has no group semantics.
            # Both keys are declared in ppo_trainer.yaml, hence bare rather than "+"
            # prefixed, and appended before user overrides so --override still wins
            # (e.g. to sweep rlvmr_val_pass over 1..31).
            cmd.extend((
                f"env.sciworld.rlvmr_eval_compat={str(RLVMR_EVAL_COMPAT).lower()}",
                f"env.sciworld.rlvmr_val_pass={RLVMR_VAL_PASS}",
            ))
        cmd.extend((
            "trainer.val_only=true",
            "trainer.val_before_train=true",
            "trainer.save_freq=-1",
            "trainer.test_freq=-1",
            "trainer.total_epochs=1",
            "trainer.resume_mode=disable",
        ))
    else:
        cmd.extend((
            "trainer.val_only=false",
            "trainer.val_before_train=true",
            f"trainer.save_freq={save_freq}",
            f"trainer.test_freq={test_freq}",
            f"trainer.total_epochs={args.epochs}",
            f"trainer.resume_mode={'auto' if args.resume else 'disable'}",
        ))
        if profile.total_training_steps is not None:
            cmd.append(f"trainer.total_training_steps={profile.total_training_steps}")

    if wandb_mode == "disabled":
        cmd.append("trainer.logger=['console']")
    else:
        cmd.append("trainer.logger=['console','wandb']")
    cmd.extend((
        f"hydra.run.dir={output_dir / 'hydra'}",
        "hydra.output_subdir=.hydra",
        "hydra.job.chdir=false",
    ))
    cmd.extend(_promote_append_overrides(cmd, args.override))

    manifest = {
        "command": args.command,
        "dataset": args.dataset,
        "method": args.method,
        "student": args.student,
        "teacher": args.teacher,
        "checkpoint": args.checkpoint,
        "run_id": args.run_id,
        "started_at": args.started_at,
        "train_seed": args.seed,
        "env_seed": env_seed,
        "rollout_seed": rollout_seed,
        "split": split,
        "checkpoint_dir": str(ckpt_dir),
        "output_dir": str(output_dir),
        "trajectory_dir": str(trajectory_dir),
        "wandb_mode": wandb_mode,
        "argv": cmd,
        "resolved_config": _resolved_config(args, method, profile, env_seed, rollout_seed, split),
        "provenance": _provenance(),
    }
    return cmd, manifest


def _val_batch_size(args: argparse.Namespace, profile) -> int:
    """The ``data.val_batch_size`` this invocation will use.

    Shared by the command builder and the manifest because the manifest records the
    eval protocol, and a record that can drift from the argv it claims to describe
    is worse than no record at all.

    ``eval_val_batch_size`` wins over the microbatch default for datasets whose
    protocol needs the whole eval set in one pass (ScienceWorld -- see the profile).
    An explicit ``--val-micro-batch-size`` still wins over both, so the microbatch
    escape hatch stays available for a memory-constrained rerun.
    """
    if args.command != "eval":
        return args.val_size if args.val_size is not None else profile.val_size
    return (
        args.val_micro_batch_size
        or profile.eval_val_batch_size
        or profile.val_micro_batch_size
    )


def _resolved_config(
    args: argparse.Namespace, method, profile, env_seed: int, rollout_seed: int, split: str | None
) -> dict:
    train_size = args.train_size if args.train_size is not None else profile.train_size
    configured_val_size = args.val_size if args.val_size is not None else profile.val_size
    save_freq = args.save_freq if args.save_freq is not None else profile.save_freq
    test_freq = args.test_freq if args.test_freq is not None else profile.test_freq
    return {
        "base_overrides": list(BASE_OVERRIDES),
        "dataset_profile": {
            "env_name": profile.env_name,
            "max_steps": profile.max_steps,
            "max_prompt_length": profile.max_prompt_length,
            "max_response_length": profile.max_response_length,
            "project": profile.project,
            "eval_splits": list(profile.eval_splits),
            "val_micro_batch_size": profile.val_micro_batch_size,
            "data_subpath": profile.data_subpath,
            "train_file": profile.train_file,
            "val_file": profile.val_file,
            "train_size": profile.train_size,
            "val_size": profile.val_size,
            "save_freq": profile.save_freq,
            "test_freq": profile.test_freq,
            "total_training_steps": profile.total_training_steps,
            "history_length": profile.history_length,
            "train_overrides": list(profile.train_overrides),
        },
        "method": {
            "trainer_module": method.trainer_module,
            "needs_teacher": method.needs_teacher,
            "trainable": method.trainable,
            "overrides": list(method.overrides),
            "kl_overrides": list(method.kl_overrides),
        },
        "action_profile": list(ACTION_PROFILES[args.dataset]),
        "eval_point": {"env_seed": env_seed, "rollout_seed": rollout_seed, "split": split},
        # The eval protocol, recorded per run so a number can never be read
        # without it.
        "eval_protocol": (
            {
                "name": "rlvmr" if RLVMR_EVAL_COMPAT else "gtl",
                "rlvmr_val_pass": RLVMR_VAL_PASS if RLVMR_EVAL_COMPAT else None,
                "val_batch_size": _val_batch_size(args, profile),
            }
            if args.command == "eval" and args.dataset == "sciworld"
            else None
        ),
        "cli": {
            "run_id": args.run_id,
            "gpus": args.gpus,
            "group_size": args.group_size,
            "train_size": train_size,
            "val_size": configured_val_size,
            "val_micro_batch_size": args.val_micro_batch_size,
            "save_freq": save_freq,
            "test_freq": test_freq,
            "total_training_steps": profile.total_training_steps,
            "epochs": args.epochs,
            "resume": args.resume,
        },
        "user_overrides": list(args.override),
    }


def _provenance() -> dict:
    try:
        import subprocess as _sp
        git_commit = _sp.run(
            ["git", "-C", str(GTL_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True,
        ).stdout.strip() or None
        git_branch = _sp.run(
            ["git", "-C", str(GTL_ROOT), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True,
        ).stdout.strip() or None
    except Exception:
        git_commit = git_branch = None
    return {
        "git_commit": git_commit,
        "git_branch": git_branch,
        "hostname": None,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "gtl_root": str(GTL_ROOT),
        "checkpoint_root": str(CKPT_ROOT),
        "python": sys.version.split()[0],
    }


_MERGED_HF_WEIGHT_GLOBS = ("*.safetensors", "pytorch_model*.bin", "consolidated.*.pth", "model*.pt")


def _is_merged_hf_checkpoint(path: Path) -> tuple[bool, str]:
    """Validate that ``path`` is a merged Hugging Face checkpoint.

    A sharded FSDP checkpoint (``global_step_N/actor/`` with ``shard*.pt`` /
    ``model.world_size_*`` and no ``config.json``) must be merged first; loading
    it directly as ``actor_rollout_ref.model.path`` fails at init.
    """
    if not path.exists():
        return False, f"checkpoint path does not exist: {path}"
    if not (path / "config.json").is_file():
        return False, f"checkpoint is not a merged HF checkpoint (missing config.json): {path}"
    weight_files = []
    for pattern in _MERGED_HF_WEIGHT_GLOBS:
        weight_files.extend(path.glob(pattern))
    if not weight_files:
        return False, (
            f"checkpoint has config.json but no model weights (sharded FSDP checkpoints "
            f"must be merged before evaluation): {path}"
        )
    return True, ""


def _require_episode_slots(args: argparse.Namespace, profile, data_root: Path) -> None:
    """Check the placeholder parquets hold enough rows for the requested batch sizes.

    The parquets carry no task content -- one row is one episode slot -- so their
    row counts are what bound ``data.train_batch_size`` and ``data.val_batch_size``.
    ``scripts/gtl/make_agent_data.py`` writes 16 train / 128 test rows by default,
    which covers every profile's own sizes but not a larger ``--train-size``.

    Worth catching here because neither failure mode names the parquet.  The train
    dataloader uses ``drop_last=True``, so too few rows makes it empty and veRL
    raises "Train dataloader is empty!" -- a minute of Ray startup later, with no
    hint that the fix is ``--train-rows``.  The val dataloader uses
    ``drop_last=False`` and simply yields a short batch, so an undersized parquet
    silently evaluates fewer episodes than the run claims.

    The message names the ``data.*`` override rather than the CLI flag that set
    it: on the eval path ``--val-size`` is ignored (see ``_val_batch_size``), so
    quoting it would send the reader after the wrong knob.
    """
    import pyarrow.parquet as pq

    train_size = args.train_size if args.train_size is not None else profile.train_size
    if args.command == "eval":
        wanted = ((profile.val_file, _val_batch_size(args, profile), "val_batch_size", "--test-rows"),)
    else:
        val_size = args.val_size if args.val_size is not None else profile.val_size
        wanted = (
            (profile.train_file, train_size, "train_batch_size", "--train-rows"),
            (profile.val_file, val_size, "val_batch_size", "--test-rows"),
        )
    for name, needed, key, rows_flag in wanted:
        rows = pq.read_metadata(data_root / name).num_rows
        if rows < needed:
            raise ValueError(
                f"{data_root / name} has {rows} episode slots but data.{key}={needed}; "
                f"regenerate with python scripts/gtl/make_agent_data.py {rows_flag} {needed} --force"
            )


def _preflight(args: argparse.Namespace, method, profile) -> None:
    """Strict preflight filesystem checks before launching a process."""
    from gtl_runner.assets import external_assets_allowed, inside, require_asset

    allow_external = external_assets_allowed(args.allow_external_assets)
    if args.command == "eval":
        checkpoint = Path(args.checkpoint)
        ok, msg = _is_merged_hf_checkpoint(checkpoint)
        if not ok:
            raise ValueError(msg)
        # A checkpoint under CKPT_ROOT is our own training output, not a foreign
        # asset, even though CKPT_ROOT now sits outside GTL_ROOT.  Requiring
        # --allow-external-assets to evaluate our own checkpoints would make the
        # flag meaningless.
        managed_ckpt = inside(checkpoint, CKPT_ROOT)
        require_asset(
            checkpoint, GTL_ROOT, "evaluation checkpoint",
            directory=True, allow_external=allow_external or managed_ckpt,
        )
    else:
        student = Path(args.student)
        if not student.exists():
            raise ValueError(f"student model not found: {student}")
        require_asset(student, GTL_ROOT, "student model", directory=student.is_dir(), allow_external=allow_external)
        if method.needs_teacher and args.teacher:
            teacher = Path(args.teacher)
            if not teacher.exists():
                raise ValueError(f"teacher model not found: {teacher}")
            require_asset(teacher, GTL_ROOT, "teacher model", directory=teacher.is_dir(), allow_external=allow_external)
    data_root = GTL_ROOT / "data" / profile.data_subpath
    for name in (profile.train_file, profile.val_file):
        path = data_root / name
        if not path.is_file():
            raise ValueError(
                f"data file missing: {path}; write the placeholder parquets with "
                "python scripts/gtl/make_agent_data.py"
            )
        require_asset(path, GTL_ROOT, f"{args.dataset} data", allow_external=allow_external)
    _require_episode_slots(args, profile, data_root)
    if args.dataset == "sciworld":
        try:
            from agent_system.environments.env_package.sciworld import build_sciworld_envs, sciworld_projection  # noqa: F401
        except ImportError as exc:
            raise ValueError(f"ScienceWorld environment package is unavailable: {exc}") from exc
        # The variation splits are generated from the pinned scienceworld jar
        # rather than committed by hand, so a missing or empty file means the
        # generator has not been run in this deployment.
        idx_dir = GTL_ROOT / "agent_system/environments/env_package/sciworld/variations_idx"
        for level in (0, 1, 2):
            idx = idx_dir / f"L{level}_idx.json"
            if not idx.is_file() or idx.stat().st_size == 0:
                raise ValueError(
                    f"ScienceWorld variation index missing or empty: {idx}; regenerate with "
                    "python agent_system/environments/env_package/sciworld/gen_variations_idx.py"
                )
        if not shutil.which("java"):
            raise ValueError(
                "ScienceWorld needs a JVM on PATH but 'java' was not found; "
                "source scripts/gtl_env.sh to put the bundled OpenJDK 21 on PATH"
            )
        # Eval defaults to RLVMR's ordering, which reads a reference index this
        # repository does not redistribute.  Without this check the run reaches
        # env construction inside a Ray actor before it notices.
        if args.command == "eval" and RLVMR_EVAL_COMPAT:
            for level in (0, 1, 2):
                ref = idx_dir / "rlvmr_reference" / f"L{level}_idx.json"
                if not ref.is_file() or ref.stat().st_size == 0:
                    raise ValueError(
                        f"RLVMR reference index missing or empty: {ref}; evaluation reads it "
                        "for item-for-item comparison. Fetch it with "
                        "python scripts/gtl/download_rlvmr_index.py (training does not need it)"
                    )
    elif args.dataset == "alfworld":
        # config_tw.yaml resolves the game files and the PDDL logic out of
        # $ALFWORLD_DATA. They come from `alfworld-download -f`, which nothing
        # else in the launch path verifies.
        for relative in ("json_2.1.1/train", "json_2.1.1/valid_seen", "json_2.1.1/valid_unseen"):
            if not (ALFWORLD_DATA / relative).is_dir():
                raise ValueError(
                    f"ALFWorld game files missing: {ALFWORLD_DATA / relative}; fetch them with "
                    "./conda-envs/alfworld/bin/alfworld-download -f"
                )
        for relative in ("logic/alfred.pddl", "logic/alfred.twl2"):
            path = ALFWORLD_DATA / relative
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(
                    f"ALFWorld logic file missing or empty: {path}; fetch it with "
                    "./conda-envs/alfworld/bin/alfworld-download -f"
                )
    elif args.dataset == "webshop":
        # The engine opens all three catalog files, items_human_ins.json
        # unconditionally, and searches a Lucene index that has to be built
        # locally. Every one of those failures otherwise lands in a Ray worker.
        for name in ("items_shuffle_1000.json", "items_ins_v2_1000.json", "items_human_ins.json"):
            path = WEBSHOP_DATA / name
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(
                    f"WebShop catalog file missing or empty: {path}; it is a manual download, "
                    "see the WebShop row of the Datasets table in README.md"
                )
        index_dir = WEBSHOP_SEARCH_ENGINE / "indexes_1k"
        if not (index_dir / "segments_1").exists():
            raise ValueError(
                f"WebShop Lucene index missing: {index_dir}; build it from the catalog with "
                "python scripts/gtl/build_webshop_index.py (run it with the WebShop interpreter)"
            )


def _eval_grid(args: argparse.Namespace, profile) -> list[tuple[int, int, str]]:
    env_seeds = _parse_int_list(args.env_seeds)
    rollout_seeds = _parse_int_list(args.rollout_seeds)
    splits = None
    if args.splits is not None:
        splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())
        if not splits:
            raise ValueError("--splits did not contain a split")
    if env_seeds is None and args.eval_seeds is not None:
        print("[eval] --eval-seeds is deprecated; use --env-seeds", file=sys.stderr)
        env_seeds = _parse_int_list(args.eval_seeds)
    if env_seeds is None:
        env_seeds = profile.eval_grid.env_seeds
    if rollout_seeds is None:
        rollout_seeds = profile.eval_grid.rollout_seeds
    if splits is None:
        splits = profile.eval_grid.splits
    for split in splits:
        if split not in profile.eval_splits:
            raise ValueError(
                f"split {split!r} is not valid for {args.dataset}; "
                f"choose one of: {', '.join(profile.eval_splits)}"
            )
    grid = EvalGrid(env_seeds=tuple(env_seeds), rollout_seeds=tuple(rollout_seeds), splits=tuple(splits))
    return grid.points()


def _write_json_atomic(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _aggregate_evaluations(
    args: argparse.Namespace, manifests: list[dict], statuses: list[dict], summary_dir: Path
) -> Path:
    if not manifests:
        raise ValueError("no evaluation runs to aggregate")

    _require_output_path(summary_dir)
    summary_dir.mkdir(parents=True, exist_ok=True)

    axes = ["env_seed", "rollout_seed", "split"]
    per_cell = []
    metric_values: dict[str, list[float]] = {}
    for manifest, status in zip(manifests, statuses):
        output_dir = Path(manifest["output_dir"])
        metrics_path = output_dir / "metrics.json"
        metrics = None
        error = None
        if status["returncode"] == 0:
            if metrics_path.is_file():
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                for key, value in metrics.items():
                    if isinstance(value, (int, float)):
                        metric_values.setdefault(key, []).append(float(value))
            else:
                error = "metrics.json missing"
        else:
            error = f"process exited with return code {status['returncode']}"
        per_cell.append({
            "env_seed": manifest["env_seed"],
            "rollout_seed": manifest["rollout_seed"],
            "split": manifest["split"],
            "returncode": status["returncode"],
            "output_dir": str(output_dir),
            "metrics": metrics,
            "error": error,
        })

    def _stats(values: list[float]) -> dict:
        count = len(values)
        mean = statistics.fmean(values) if values else 0.0
        # Sample standard deviation (n-1 denominator); 0.0 when undefined.
        sample_sd = statistics.stdev(values) if count > 1 else 0.0
        sem = sample_sd / (count ** 0.5) if count > 0 else 0.0
        return {"count": count, "mean": mean, "sample_sd": sample_sd, "sem": sem}

    aggregate = {key: _stats(values) for key, values in metric_values.items()}

    # Per-axis breakdowns: for each axis, group successful cells by that axis's
    # value and compute stats.  Failed cells are excluded from the stats but
    # remain listed in per_cell.
    per_axis: dict[str, dict[str, dict]] = {}
    for axis in axes:
        by_value: dict[str, dict[str, list[float]]] = {}
        for cell in per_cell:
            if cell["returncode"] != 0 or cell["metrics"] is None:
                continue
            axis_value = str(cell[axis])
            for key, value in (cell["metrics"] or {}).items():
                if isinstance(value, (int, float)):
                    by_value.setdefault(axis_value, {}).setdefault(key, []).append(float(value))
        per_axis[axis] = {
            axis_value: {key: _stats(vals) for key, vals in metrics.items()}
            for axis_value, metrics in by_value.items()
        }

    expected = len(manifests)
    completed = sum(item["returncode"] == 0 and item["metrics"] is not None for item in per_cell)
    summary = {
        "dataset": args.dataset,
        "method": args.method,
        "checkpoint": args.checkpoint,
        "run_id": getattr(args, "run_id", None),
        "started_at": getattr(args, "started_at", None),
        "train_seed": args.seed,
        "axes": axes,
        "expected_cells": expected,
        "completed_cells": completed,
        "complete": completed == expected,
        "per_cell": per_cell,
        "metrics": aggregate,
        "per_axis": per_axis,
    }
    _write_json_atomic(summary_dir / "summary.json", summary)

    metric_names = sorted({key for item in per_cell for key in (item["metrics"] or {})})
    columns = [*axes, "returncode", "error", *metric_names]
    rows = ["\t".join(columns)]
    for item in per_cell:
        metrics = item["metrics"] or {}
        values = [item["env_seed"], item["rollout_seed"], item["split"], item["returncode"], item["error"] or ""]
        values.extend(metrics.get(key, "") for key in metric_names)
        rows.append("\t".join(str(value) for value in values))
    (summary_dir / "per_cell.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return summary_dir


def _prepare(args: argparse.Namespace, manifest: dict) -> Path:
    ckpt_dir = Path(manifest["checkpoint_dir"])
    output_dir = Path(manifest["output_dir"])
    trajectory_dir = Path(manifest["trajectory_dir"])
    managed_paths = (ckpt_dir, output_dir, trajectory_dir)
    occupied = [path for path in managed_paths if path.exists() and any(path.iterdir())]
    if args.resume:
        if args.command != "train":
            raise ValueError("--resume is only valid for training")
        if not ckpt_dir.exists() or not any(ckpt_dir.iterdir()):
            raise FileNotFoundError(f"resume checkpoint directory is empty or missing: {ckpt_dir}")
    elif occupied:
        paths = ", ".join(str(path) for path in occupied)
        raise FileExistsError(f"run ID already contains artifacts; choose a new --run-id: {paths}")
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectory_dir.mkdir(parents=True, exist_ok=True)
    if args.command == "train":
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(output_dir / "run_config.json", manifest)
    (output_dir / "RUN_ARGV.txt").write_text(shlex.join(manifest["argv"]) + "\n", encoding="utf-8")
    return output_dir


def _run_command(
    cmd: list[str], output_dir: Path, env: dict[str, str], started_at: str | None = None
) -> dict:
    status_path = output_dir / "run_status.json"
    started = started_at or _timestamp()
    started_monotonic = time.monotonic()
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    # run.log is a file, so the child's stdout is block-buffered (4KB) while its
    # stderr stays line-buffered. Without this, console metrics ("step:N - ...")
    # and the config dump only reach run.log in bursts -- and are lost entirely
    # if the run is killed -- while tqdm progress (stderr) arrives live.
    env = {**env, "PYTHONUNBUFFERED": "1"}

    def status(returncode: int, interrupted: bool, signal_name: str | None = None) -> dict:
        value = {
            "returncode": returncode,
            "interrupted": interrupted,
            "started_at": started,
            "finished_at": _timestamp(),
            "duration_seconds": round(time.monotonic() - started_monotonic, 3),
            "status": "succeeded" if returncode == 0 else ("interrupted" if interrupted else "failed"),
        }
        if signal_name:
            value["signal"] = signal_name
        return value

    def handle_sigterm(_signum, _frame):
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, handle_sigterm)
    try:
        with (output_dir / "run.log").open("a", encoding="utf-8") as log:
            result = subprocess.run(cmd, cwd=GTL_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        result_status = status(result.returncode, False)
    except KeyboardInterrupt:
        result_status = status(130, True, "SIGINT")
        _write_json_atomic(status_path, result_status)
        raise
    except SystemExit as exc:
        returncode = exc.code if isinstance(exc.code, int) else 143
        result_status = status(returncode, True, "SIGTERM")
        _write_json_atomic(status_path, result_status)
        raise
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
    _write_json_atomic(status_path, result_status)
    return result_status


def main(argv: list[str] | None = None) -> int:
    args = _base_parser().parse_args(argv)
    if args.command == "methods":
        for method_id, method in METHODS.items():
            print(f"{method_id}\t{method.trainer_module}\tteacher={method.needs_teacher}\ttrainable={method.trainable}\tkl={','.join(method.kl_overrides) or 'none'}")
        return 0

    _require_common(args)
    args.run_id = _resolve_run_id(args)
    args.started_at = _timestamp()
    method = get_method(args.method)
    profile = get_profile(args.dataset)

    if args.command == "train":
        grid = [(args.seed, 0, None)]
    else:
        grid = _eval_grid(args, profile)

    if args.execute and not args.skip_preflight:
        _preflight(args, method, profile)

    manifests = []
    statuses = []
    if args.command == "train":
        # Stated on its own line because the only other record of it is
        # trainer.default_local_dir, buried inside a ~4 KB argv dump.  A launcher
        # that forgets to source scripts/gtl_env.sh gets the GTL_ROOT default.
        print(f"[paths] checkpoint root: {CKPT_ROOT}", file=sys.stderr)
    for env_seed, rollout_seed, split in grid:
        cmd, manifest = _build_command(args, env_seed, rollout_seed, split)
        print(shlex.join(cmd))
        if not args.execute:
            continue
        output_dir = _prepare(args, manifest)
        env = os.environ.copy()
        env["WANDB_MODE"] = manifest["wandb_mode"]
        status = _run_command(cmd, output_dir, env, manifest["started_at"])
        manifests.append(manifest)
        statuses.append(status)

    if args.execute and args.command == "eval":
        summary_dir = EVALUATION_ROOT / _identity(args) / args.run_id
        _aggregate_evaluations(args, manifests, statuses, summary_dir)
        print(f"Evaluation summary: {summary_dir / 'summary.json'}")
    failures = [status["returncode"] for status in statuses if status["returncode"]]
    return failures[0] if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
