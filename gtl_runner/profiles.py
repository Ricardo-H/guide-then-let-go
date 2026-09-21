"""Canonical dataset, action, and evaluation profiles for the GTL runner.

These profiles are the single source of truth for dataset-specific parameters,
the canonical action surface, and the canonical evaluation grid.  They live
outside the CLI so they can be unit-tested and referenced without constructing a
command.  The CLI imports :data:`DATASET_PROFILES`, :data:`ACTION_PROFILES` and
:data:`EVAL_GRIDS` instead of hard-coding dataset behaviour.

The training overrides embedded in each :class:`DatasetProfile` are the 8-GPU
single-node configuration.  Scaling the node count does not change them: per-GPU
micro-batch sizes, tensor-parallel size, GPU memory utilisation and the KL
schedule are GPU-count independent.  Only the total train batch size scales with
the node width and is left to the CLI caller.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class EvalGrid:
    """Canonical evaluation grid axes for a dataset.

    Each grid point is the cartesian product ``env_seeds x rollout_seeds x
    splits`` and becomes one independent validation process.  ``env_seed`` seeds
    the environment workers (``env.seed``); ``rollout_seed`` seeds the rollout
    generation engine (``actor_rollout_ref.rollout.seed``) and is only
    meaningful when validation samples (``val_kwargs.do_sample=true``);
    ``split`` selects the validation partition where the environment exposes one.
    """

    env_seeds: tuple[int, ...]
    rollout_seeds: tuple[int, ...]
    splits: tuple[str, ...]

    def points(self) -> list[tuple[int, int, str]]:
        return [
            (env_seed, rollout_seed, split)
            for env_seed in self.env_seeds
            for rollout_seed in self.rollout_seeds
            for split in self.splits
        ]


@dataclass(frozen=True)
class DatasetProfile:
    """Canonical, dataset-specific configuration extracted from the CLI."""

    env_name: str
    max_steps: int
    max_prompt_length: int
    max_response_length: int
    project: str
    eval_splits: tuple[str, ...]
    eval_grid: EvalGrid
    # 8-GPU Hydra overrides applied for training.  These are GPU-count
    # independent (per-GPU micro-batches, tensor-parallel size, GPU memory
    # utilisation, ref offload, gamma, eval split, env flags, KL-invariant infra
    # flags).  Values shared by every dataset (truncation, history_length) live in
    # the CLI base overrides, not here.
    train_overrides: tuple[str, ...] = ()
    # Validation is chunked into microbatches of this size so partial failures
    # preserve earlier microbatch results (see ``emit eval microbatches``).
    val_micro_batch_size: int = 32
    # Datasets whose eval protocol requires the whole eval set in ONE batch set
    # this instead, giving up the microbatch fault tolerance to buy comparability.
    # ScienceWorld does: RLVMR's number comes from a single 128-episode validation
    # pass whose variation sample is drawn once per reset, so splitting it into
    # microbatches would either re-draw (a different sample than theirs) or repeat
    # (the same 128 scored four times). ``None`` keeps the microbatch behaviour.
    eval_val_batch_size: Optional[int] = None
    # Dataset path relative to GTL_ROOT/data: a small schema-only parquet.
    data_subpath: str = "verl-agent/text"
    # Dataset-specific canonical data names and default sample counts.
    train_file: str = "train.parquet"
    val_file: str = "test.parquet"
    train_size: int = 16
    val_size: int = 128
    save_freq: int = 10
    test_freq: int = 5
    total_training_steps: Optional[int] = None
    # Turns of interaction history shown in the prompt.
    history_length: int = 2
    # ScienceWorld only: the JVM's own step budget (env.sciworld.env_step_limit).
    # Must stay strictly above ``max_steps`` -- see the sciworld profile below.
    # ``None`` for datasets whose environment has no separate internal limit.
    env_step_limit: Optional[int] = None

    @property
    def eval_project(self) -> str:
        """Evaluation runs log to their own project, ``<project>_eval``.

        An eval sweep expands to ``env_seeds x rollout_seeds x splits`` processes
        that each log a single step, so keeping them out of the training project
        keeps the training curves readable.
        """
        return f"{self.project}_eval"

    def split_override(self, split: str) -> Optional[str]:
        """Return the Hydra override that selects ``split`` for evaluation."""
        if self.env_name.startswith("alfworld"):
            return f"env.alfworld.eval_dataset={split}"
        # ScienceWorld selects its eval partition the same way, but ``env_name``
        # is the bare string, so match it exactly rather than by prefix.
        if self.env_name == "sciworld":
            return f"env.sciworld.eval_dataset={split}"
        # WebShop exposes no in-distribution/out-of-distribution partition; the
        # split label is bookkeeping only.
        return None


# Canonical ALFWorld action vocabulary.  This mirrors
# ``agent_system/environments/env_package/alfworld/envs.py``; the test
# ``test_alfworld_action_profile_matches_env`` keeps the two in sync.
ALF_ACTION_LIST: tuple[str, ...] = (
    "pass", "goto", "pick", "put", "open", "close", "toggle",
    "heat", "clean", "cool", "slice", "inventory", "examine", "look",
)

# WebShop exposes a free-form text action surface: the model emits
# ``<action>...</action>`` containing a search query or a click target; the
# environment returns ``available_actions`` dynamically.  There is no fixed
# vocabulary, so the profile records only the action surface schema.
WEBSHOP_ACTION_SURFACE: tuple[str, ...] = (
    "search[query]",
    "click[item|buyable|next|back]",
)

# ScienceWorld exposes a free-form text action surface like WebShop: the model
# emits ``<action>...</action>`` holding a natural-language command, and the
# environment returns the grounded action pool dynamically.  ``sciworld_projection``
# validates only the wrapper format -- not membership in the pool, because
# ScienceWorld already reports unrecognised commands through the observation text
# -- so there is no fixed vocabulary to record here.
SCIWORLD_ACTION_SURFACE: tuple[str, ...] = (
    "<action>natural language command</action>",
)

ACTION_PROFILES: dict[str, tuple[str, ...]] = {
    "alfworld": ALF_ACTION_LIST,
    "webshop": WEBSHOP_ACTION_SURFACE,
    "sciworld": SCIWORLD_ACTION_SURFACE,
}


# 8-GPU ALFWorld training overrides (GRPO).
# max_response_length stays at the CLI base default (512).
# ppo_mini_batch_size=256 is valid with train_batch_size=16 because the
# multi-turn rollout flattens each of the 16 x group_size(8)=128 trajectories
# across turns (rollout_loop.gather_rollout_data emits one row per turn), so the
# actor sees far more than 256 rows per step; verl's
# ``train_batch_size >= ppo_mini_batch_size`` guard is intentionally commented out
# (ray_trainer.py).
ALF_TRAIN_OVERRIDES: tuple[str, ...] = (
    "actor_rollout_ref.actor.ppo_mini_batch_size=256",
    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=32",
    "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32",
    "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32",
    "actor_rollout_ref.ref.fsdp_config.param_offload=true",
    "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
    "actor_rollout_ref.rollout.gpu_memory_utilization=0.6",
    "actor_rollout_ref.rollout.enforce_eager=false",
    "actor_rollout_ref.rollout.free_cache_engine=false",
    # Off: one FSDP->vLLM weight sync per rollout phase rather than one per
    # environment turn.  The per-turn path re-enters the sharding manager, which
    # re-seeds the engine's CUDA RNG from the per-dp-rank generator every time
    # (fsdp_vllm.py:213), so the two settings do not produce the same sampling
    # stream.  Part of the protocol, not a speed knob.
    "actor_rollout_ref.rollout.reuse_weights_across_turns=false",
    "algorithm.gamma=0.95",
    "env.alfworld.eval_dataset=eval_out_of_distribution",
)

# 8-GPU WebShop training overrides (GRPO).
# max_response_length=1024 is driven by ``DatasetProfile.max_response_length``
# (the CLI sets ``data.max_response_length`` from it), so it is not repeated
# here.  ppo_mini_batch_size=64 is valid with train_batch_size=16 for the same
# multi-turn-flattening reason as ALFWorld (128 trajectories x turns >> 64).
WEB_TRAIN_OVERRIDES: tuple[str, ...] = (
    "actor_rollout_ref.actor.ppo_mini_batch_size=64",
    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4",
    "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8",
    "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8",
    "actor_rollout_ref.ref.fsdp_config.param_offload=true",
    "actor_rollout_ref.rollout.tensor_model_parallel_size=2",
    "actor_rollout_ref.rollout.gpu_memory_utilization=0.45",
    "actor_rollout_ref.rollout.enforce_eager=false",
    "actor_rollout_ref.rollout.free_cache_engine=false",
    # Off -- see the ALFWorld profile's note.
    "actor_rollout_ref.rollout.reuse_weights_across_turns=false",
    "env.webshop.use_small=true",
    "env.webshop.human_goals=false",
)

# ScienceWorld profile from RLVMR's examples/grpo_trainer/run_sciworld.sh.  Cite the
# *grpo_trainer* script specifically: RLVMR ships three ScienceWorld launchers and they
# disagree on the step budget -- grpo_trainer and gigpo_trainer are total_epochs=150,
# while rlvmr_trainer (their own method) is 100.  Our baselines are GRPO/GiGPO, so 150
# is the matching budget.  The batch/micro-batch and vLLM values coincide with
# ALFWorld's; the ScienceWorld-specific entries are the CPU budget, the simplifications
# preset, and the invalid-action penalty.
#
# ``algorithm.gamma`` is deliberately absent: the RLVMR script does not set it,
# so it stays at the config default rather than inheriting ALFWorld's 0.95.
# ``env.sciworld.env_step_limit`` is also absent here -- the CLI emits it from
# ``profile.env_step_limit`` (see ``_build_command``), which is pinned ABOVE
# ``max_steps`` on purpose.
SCIWORLD_TRAIN_OVERRIDES: tuple[str, ...] = (
    "actor_rollout_ref.actor.ppo_mini_batch_size=256",
    # RLVMR's micro-batch and KV-cache fraction.  Throughput knobs, not training
    # math: 256/8 = 32 per GPU either way, so the gradient is identical.
    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16",
    "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16",
    "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16",
    "actor_rollout_ref.ref.fsdp_config.param_offload=true",
    "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
    "actor_rollout_ref.rollout.gpu_memory_utilization=0.5",
    "actor_rollout_ref.rollout.enforce_eager=false",
    "actor_rollout_ref.rollout.free_cache_engine=false",
    # Off -- see the ALFWorld profile's note.
    "actor_rollout_ref.rollout.reuse_weights_across_turns=false",
    # Every ScienceWorld worker owns a JVM, and there are train_batch_size *
    # group_size of them plus val_batch_size more.  0.2 is RLVMR's default; the
    # CLI base default of 0.1 under-reserves and 0.5 would ask for 128 CPUs.
    "env.resources_per_worker.num_cpus=0.2",
    # 'unseen' is RLVMR's level 1 (the jar's test variations). Their script sets
    # generalization_level=0; levels 0 and 1 share one train set, so this changes
    # only which partition the in-training val pass reports -- we report the harder
    # one, as the ALFWorld profile does. Final numbers come from the managed eval
    # grid, which sweeps seen / unseen / unseen_task regardless.
    "env.sciworld.eval_dataset=unseen",
    # Comparability switch: scores under different presets are not comparable, so
    # this is pinned rather than left to the config default.
    "env.sciworld.simplifications_preset=easy",
    # OFF for ScienceWorld: RLVMR's run_sciworld.sh sets it False, while its
    # run_alfworld.sh sets it True.  This is a reward difference, so it is pinned
    # per dataset rather than left to the CLI base override.
    "actor_rollout_ref.actor.use_invalid_action_penalty=false",
)


DATASET_PROFILES: dict[str, DatasetProfile] = {
    "alfworld": DatasetProfile(
        env_name="alfworld/AlfredTWEnv",
        max_steps=50,
        max_prompt_length=2048,
        max_response_length=512,
        project="gtl_alfworld",
        eval_splits=("eval_in_distribution", "eval_out_of_distribution"),
        eval_grid=EvalGrid(
            env_seeds=(0,),
            rollout_seeds=(0, 1, 2),
            splits=("eval_in_distribution", "eval_out_of_distribution"),
        ),
        train_overrides=ALF_TRAIN_OVERRIDES,
        val_micro_batch_size=32,
    ),
    "webshop": DatasetProfile(
        env_name="Webshop",
        max_steps=15,
        max_prompt_length=4096,
        max_response_length=1024,
        project="gtl_webshop",
        eval_splits=("default",),
        eval_grid=EvalGrid(
            env_seeds=(0, 1, 2, 3, 4),
            rollout_seeds=(0,),
            splits=("default",),
        ),
        train_overrides=WEB_TRAIN_OVERRIDES,
        val_micro_batch_size=32,
    ),
    "sciworld": DatasetProfile(
        # Matched by ``"sciworld" in config.env.env_name.lower()`` in env_manager.
        env_name="sciworld",
        # RLVMR's run_sciworld.sh sets env.max_steps=30. The rollout loop, not the
        # JVM, does this truncation.
        max_steps=30,
        # RLVMR leaves the JVM's own budget at ScienceWorld's default of 100, i.e.
        # deliberately ABOVE max_steps, so 'done' means genuine termination
        # (task complete, or a negative score) and never mere truncation.
        env_step_limit=100,
        # RLVMR's values.  At max_steps=30 the 512 response cap inherited from the
        # ALFWorld/WebShop profiles binds, and a clipped response is a truncated
        # action, so this is a reward difference and not merely a padding one.
        max_prompt_length=6000,
        max_response_length=1024,
        project="gtl_sciworld",
        # RLVMR's three generalisation levels, under the conventional seen/unseen
        # names (RLVMR's own Table 2 labels them Seen-L0 / Unseen-L1 / Unseen-L2,
        # so this is a renaming and not a different protocol).  ``seen`` evaluates
        # ScienceWorld's dev variations and ``unseen`` its test variations; those
        # two are the jar's own partitions and share one train set.
        # ``unseen_task`` holds out ten whole tasks and therefore has its OWN
        # train set.  env_manager maps the label onto the level, and still accepts
        # the pre-rename ``eval_*`` strings as aliases.
        eval_splits=(
            "seen",
            "unseen",
            "unseen_task",
        ),
        # The default grid is seen x unseen only -- 6 cells, not 9.
        #
        # ``unseen_task`` is deliberately NOT a default: the label selects the
        # training partition too, so a task-level generalisation number is only
        # meaningful for a checkpoint trained on unseen_task's own 19 tasks.
        # Request it explicitly with --splits unseen_task, paired with a 19-task
        # run.
        eval_grid=EvalGrid(
            env_seeds=(0,),
            rollout_seeds=(0, 1, 2),
            splits=(
                "seen",
                "unseen",
            ),
        ),
        train_overrides=SCIWORLD_TRAIN_OVERRIDES,
        val_micro_batch_size=32,
        # RLVMR's run_sciworld.sh sets val_data_size=128 and passes it straight to
        # data.val_batch_size, so their published number is one 128-episode pass.
        # Match it exactly: under rlvmr_eval_compat the variation sample is drawn
        # once per reset, so a microbatched eval would not be their sample at all.
        eval_val_batch_size=128,
        # RLVMR's SciWorldEnvironmentManager calls build_text_obs without passing
        # history_length, so it uses that method's default of 2 -- the same value
        # our ALFWorld and WebShop profiles use.
        history_length=2,
    ),
}


def get_profile(dataset: str) -> DatasetProfile:
    try:
        return DATASET_PROFILES[dataset]
    except KeyError as exc:
        names = ", ".join(DATASET_PROFILES)
        raise ValueError(f"unknown dataset {dataset!r}; choose one of: {names}") from exc
