import json
import re
from datetime import datetime, timezone
import os
from pathlib import Path

import pytest

from gtl_runner.assets import require_asset
from gtl_runner.cli import (
    BASE_OVERRIDES,
    CKPT_ROOT,
    GTL_ROOT,
    RLVMR_EVAL_COMPAT,
    RLVMR_VAL_PASS,
    _RUN_ID_PATTERN,
    _aggregate_evaluations,
    _base_parser,
    _build_command,
    _default_run_id,
    _eval_grid,
    _is_merged_hf_checkpoint,
    _paths,
    _preflight,
    _require_episode_slots,
    _prepare,
    _require_common,
    _resolve_run_id,
    _run_command,
)
from gtl_runner.methods import METHODS, get_method
from gtl_runner.profiles import ALF_ACTION_LIST, DATASET_PROFILES, get_profile


def parse(*args):
    return _base_parser().parse_args(list(args))


# ---------------------------------------------------------------------------
# Method identity: explicit KL
# ---------------------------------------------------------------------------


def test_grpo_method_has_explicit_actor_kl():
    kl = METHODS["grpo"].kl_overrides
    assert "actor_rollout_ref.actor.use_kl_loss=true" in kl
    assert "actor_rollout_ref.actor.kl_loss_type=low_var_kl" in kl
    assert "actor_rollout_ref.actor.kl_loss_coef=0.01" in kl


@pytest.mark.parametrize(
    "method_id",
    ["grpo_opd", "sod", "atod", "global-2", "prompt_only"],
)
def test_opd_methods_explicit_no_actor_kl(method_id):
    # OPD/GTL divergence lives in the advantage/reverse-KL loss, never an actor
    # KL-to-reference penalty.  Declared explicitly, not silently defaulted.
    assert METHODS[method_id].kl_overrides == ("actor_rollout_ref.actor.use_kl_loss=false",)


def test_cli_base_does_not_silently_set_kl_loss():
    # The CLI base must never set use_kl_loss or kl_loss_*; KL is method-specific.
    for override in BASE_OVERRIDES:
        assert "use_kl_loss" not in override
        assert "kl_loss_coef" not in override
        assert "kl_loss_type" not in override


def test_grpo_train_command_carries_legacy_kl(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse("train", "--dataset", "alfworld", "--method", "grpo", "--student", "student")
    _require_common(args)
    command, _ = _build_command(args, 0)
    assert "actor_rollout_ref.actor.use_kl_loss=true" in command
    assert "actor_rollout_ref.actor.kl_loss_type=low_var_kl" in command
    assert "actor_rollout_ref.actor.kl_loss_coef=0.01" in command


def test_single_grpo_method_takes_cross_step_statistics(monkeypatch):
    # There is exactly one GRPO method.  It relies on cross-step group statistics
    # rather than the zero-variance guard, which must not reappear as a second
    # "stabilized" GRPO id.
    assert "grpo_zvar" not in METHODS
    assert METHODS["grpo"].overrides == ()
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse("train", "--dataset", "alfworld", "--method", "grpo", "--student", "student")
    _require_common(args)
    command, _ = _build_command(args, 0)
    assert "algorithm.compute_mean_std_cross_steps=true" in command
    assert "algorithm.zero_variance_advantage=true" not in command


def test_managed_protocol_pins_the_three_rollout_flags():
    # These three are one protocol unit and must not drift apart silently.
    assert "algorithm.compute_mean_std_cross_steps=true" in BASE_OVERRIDES
    assert "actor_rollout_ref.rollout.multi_turn.enable=false" in BASE_OVERRIDES
    for profile in DATASET_PROFILES.values():
        assert (
            "actor_rollout_ref.rollout.reuse_weights_across_turns=false"
            in profile.train_overrides
        )


def test_grpo_opd_train_command_disables_actor_kl(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse(
        "train", "--dataset", "alfworld", "--method", "grpo_opd", "--student", "student",
        "--teacher", "/tmp/gtl-fixtures/models/teacher",
    )
    _require_common(args)
    command, _ = _build_command(args, 7)
    assert "actor_rollout_ref.actor.use_kl_loss=false" in command
    assert "+algorithm.sod.opd_only=false" in command
    assert "verl.trainer.main_sod" in command
    assert not any("/tmp/gtl-legacy/" in value for value in command)


def test_atod_train_command_uses_the_atod_trainer(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse(
        "train", "--dataset", "alfworld", "--method", "atod", "--student", "student",
        "--teacher", "/tmp/gtl-fixtures/models/teacher",
    )
    _require_common(args)
    command, _ = _build_command(args, 7)
    assert "verl.trainer.main_atod" in command
    assert "actor_rollout_ref.actor.use_kl_loss=false" in command


def test_sod_train_command_uses_the_stepwise_mode(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse(
        "train", "--dataset", "alfworld", "--method", "sod", "--student", "student",
        "--teacher", "/tmp/gtl-fixtures/models/teacher",
    )
    _require_common(args)
    command, _ = _build_command(args, 7)
    assert "verl.trainer.main_sod" in command
    assert "+algorithm.sod.mode=stepwise" in command


def test_teacher_baselines_receive_no_teacher_score(monkeypatch):
    # teacher_score is the measured success rate feeding global-2's outcome-gap
    # gate.  The fixed-weight / fixed-schedule baselines never read it, so
    # appending one would be a silent, meaningless config under their runs.
    for method_id in ("grpo_opd", "sod", "atod"):
        command = _gtl_train_command(monkeypatch, "alfworld", method_id, ALF_TEACHER)
        assert not any("gtl.teacher_score" in value for value in command), method_id


def test_no_method_carries_skill_or_self_distillation_config(monkeypatch):
    # The skill-conditioned self-distillation line (SDAR/RLSD) is gone: the
    # teacher is always a separate model served by the RefPolicy worker.  A
    # ``skills_dir`` or ``use_external_teacher`` override reappearing here would
    # mean the dead branch has been wired back in.
    for method_id in ("grpo_opd", "sod", "atod", "global-2"):
        command = _gtl_train_command(monkeypatch, "alfworld", method_id, ALF_TEACHER)
        assert not any("skills_dir" in value for value in command), method_id
        assert not any("skill_all" in value for value in command), method_id
        assert not any("use_external_teacher" in value for value in command), method_id


def test_prompt_only_is_eval_only():
    args = parse("train", "--dataset", "alfworld", "--method", "prompt_only", "--student", "model")
    with pytest.raises(ValueError, match="evaluation-only"):
        _require_common(args)


def test_train_size_must_be_divisible_by_gpus():
    args = parse(
        "train", "--dataset", "alfworld", "--method", "grpo", "--student", "student",
        "--train-size", "1", "--gpus", "2",
    )
    with pytest.raises(ValueError, match="must be divisible"):
        _require_common(args)


def test_dataset_default_train_size_is_validated():
    args = parse(
        "train", "--dataset", "alfworld", "--method", "grpo", "--student", "student",
        "--gpus", "3",
    )
    with pytest.raises(ValueError, match=r"--train-size \(16\)"):
        _require_common(args)


def test_legacy_loss_space_opd_id_stays_unregistered():
    # ``pure_opd`` denotes a loss-space KD objective.  The advantage-space
    # baseline is registered as ``grpo_opd`` instead, so the two unlike
    # algorithms can never be referenced by the same name.
    assert "pure_opd" not in METHODS
    assert "sod_pure_opd" not in METHODS


def test_paper_baselines_are_registered():
    # The three comparison baselines the paper reports.  Each must be present
    # under its registered name so the main-table rows are reproducible.
    for method_id in ("grpo_opd", "sod", "atod"):
        assert method_id in METHODS


def test_sod_and_grpo_opd_differ_in_mode_only():
    # Both are advantage-space OPD on the same trainer; the ONLY thing that
    # separates the uniform baseline from the adaptive one is the weight mode.
    grpo_opd = METHODS["grpo_opd"].overrides
    sod = METHODS["sod"].overrides
    assert "+algorithm.sod.mode=uniform" in grpo_opd
    assert "+algorithm.sod.mode=stepwise" in sod
    shared = set(grpo_opd) & set(sod)
    assert "+algorithm.sod.opd_only=false" in shared
    assert "+algorithm.sod.opd_coef=1.0" in shared


def test_atod_anneals_on_a_fixed_time_schedule():
    # The contrast case against global-2: the teacher weight is driven by the
    # training step count alone, never by a measured outcome.
    overrides = METHODS["atod"].overrides
    assert "+algorithm.atod.enable_coef_anneal=true" in overrides
    assert "+algorithm.atod.coef_anneal_steps=80" in overrides
    assert "+algorithm.atod.enable_tip=true" in overrides
    assert "+algorithm.atod.tip_mean_preserve=false" in overrides
    assert "+algorithm.atod.enable_soft_curriculum=false" in overrides
    # No outcome-gap key may leak into the baseline.
    assert not any("algorithm.gtl" in value for value in overrides)


def test_atod_uses_the_atod_trainer():
    assert METHODS["atod"].trainer_module == "verl.trainer.main_atod"
    # grpo_opd/sod share the SOD trainer; only atod has its own.
    assert METHODS["grpo_opd"].trainer_module == "verl.trainer.main_sod"
    assert METHODS["sod"].trainer_module == "verl.trainer.main_sod"



# ---------------------------------------------------------------------------
# Canonical action profile (golden)
# ---------------------------------------------------------------------------


def test_alfworld_action_profile_matches_env_source():
    """Golden: gtl_runner profiles must mirror the vendored env action list."""
    envs_py = Path(__file__).resolve().parents[2] / "agent_system" / "environments" / "env_package" / "alfworld" / "envs.py"
    text = envs_py.read_text(encoding="utf-8")
    match = re.search(r"ALF_ACTION_LIST\s*=\s*\[([^\]]*)\]", text)
    assert match, "ALF_ACTION_LIST literal not found in alfworld/envs.py"
    env_actions = tuple(re.findall(r'"([^"]+)"', match.group(1)))
    assert ALF_ACTION_LIST == env_actions


def test_webshop_action_profile_is_free_form_surface():
    from gtl_runner.profiles import ACTION_PROFILES, WEBSHOP_ACTION_SURFACE
    # WebShop has no finite action vocab; the profile records the surface only.
    assert get_profile("webshop").env_name == "Webshop"
    assert ACTION_PROFILES["webshop"] == WEBSHOP_ACTION_SURFACE
    assert "search[query]" in WEBSHOP_ACTION_SURFACE


def test_sciworld_action_profile_is_free_form_surface():
    from gtl_runner.profiles import ACTION_PROFILES, SCIWORLD_ACTION_SURFACE
    # Like WebShop, ScienceWorld grounds its action pool per step and
    # sciworld_projection validates only the <action> wrapper, so there is no
    # finite vocabulary to mirror.
    assert get_profile("sciworld").env_name == "sciworld"
    assert ACTION_PROFILES["sciworld"] == SCIWORLD_ACTION_SURFACE
    assert "<action>" in SCIWORLD_ACTION_SURFACE[0]


# ---------------------------------------------------------------------------
# Evaluation grid: distinct env_seed / rollout_seed / split
# ---------------------------------------------------------------------------


def test_alfworld_eval_grid_canonical_six_cells():
    grid = _eval_grid(parse(
        "eval", "--dataset", "alfworld", "--method", "grpo", "--student", "s",
        "--checkpoint", "/tmp/gtl-fixtures/checkpoints/m",
    ), get_profile("alfworld"))
    assert grid == [
        (0, 0, "eval_in_distribution"),
        (0, 0, "eval_out_of_distribution"),
        (0, 1, "eval_in_distribution"),
        (0, 1, "eval_out_of_distribution"),
        (0, 2, "eval_in_distribution"),
        (0, 2, "eval_out_of_distribution"),
    ]


def test_webshop_eval_grid_canonical_five_cells():
    grid = _eval_grid(parse(
        "eval", "--dataset", "webshop", "--method", "grpo", "--student", "s",
        "--checkpoint", "/tmp/gtl-fixtures/checkpoints/m",
    ), get_profile("webshop"))
    assert grid == [
        (0, 0, "default"), (1, 0, "default"), (2, 0, "default"),
        (3, 0, "default"), (4, 0, "default"),
    ]


def test_sciworld_eval_grid_defaults_to_seen_and_unseen():
    """Six cells, not nine: seen x unseen x three rollout seeds.

    ``unseen_task`` is a valid split but not a default one: the label selects the
    TRAINING partition as well as the eval partition, so a task-level generalisation
    number only means anything for a checkpoint trained on unseen_task's own 19
    tasks.
    """
    grid = _eval_grid(parse(
        "eval", "--dataset", "sciworld", "--method", "grpo", "--student", "s",
        "--checkpoint", "/tmp/gtl-fixtures/checkpoints/m",
    ), get_profile("sciworld"))
    assert grid == [
        (0, 0, "seen"),
        (0, 0, "unseen"),
        (0, 1, "seen"),
        (0, 1, "unseen"),
        (0, 2, "seen"),
        (0, 2, "unseen"),
    ]
    # Still requestable explicitly, for a run that actually trained on 19 tasks.
    opt_in = _eval_grid(parse(
        "eval", "--dataset", "sciworld", "--method", "grpo", "--student", "s",
        "--checkpoint", "/tmp/gtl-fixtures/checkpoints/m",
        "--splits", "unseen_task", "--rollout-seeds", "0",
    ), get_profile("sciworld"))
    assert opt_in == [(0, 0, "unseen_task")]


def test_sciworld_split_labels_map_to_rlvmr_levels():
    """The seen/unseen labels must resolve to RLVMR's L0/L1/L2, and the
    pre-rename ``eval_*`` strings must keep resolving to the same levels.

    The label is ours to name -- ScienceWorld's API exposes only
    get_variations_train/dev/test -- but the *level* it selects is RLVMR's, and it
    picks the training set as well as the eval one (unseen_task trains on 19 tasks,
    not 29), so the mapping is pinned here.
    """
    from agent_system.environments.env_manager import (
        SCIWORLD_CANONICAL_EVAL_SPLITS,
        SCIWORLD_EVAL_LEVELS,
    )

    assert SCIWORLD_EVAL_LEVELS["seen"] == 0
    assert SCIWORLD_EVAL_LEVELS["unseen"] == 1
    assert SCIWORLD_EVAL_LEVELS["unseen_task"] == 2
    assert SCIWORLD_EVAL_LEVELS["eval_in_distribution"] == SCIWORLD_EVAL_LEVELS["seen"]
    assert SCIWORLD_EVAL_LEVELS["eval_out_of_distribution"] == SCIWORLD_EVAL_LEVELS["unseen"]
    assert SCIWORLD_EVAL_LEVELS["eval_unseen_task"] == SCIWORLD_EVAL_LEVELS["unseen_task"]
    # The profile's grid and the environment's vocabulary must not drift apart.
    assert get_profile("sciworld").eval_splits == SCIWORLD_CANONICAL_EVAL_SPLITS


def test_eval_grid_user_override_axes():
    grid = _eval_grid(parse(
        "eval", "--dataset", "alfworld", "--method", "grpo", "--student", "s",
        "--checkpoint", "/tmp/gtl-fixtures/checkpoints/m",
        "--env-seeds", "5,6", "--rollout-seeds", "9", "--splits", "eval_in_distribution",
    ), get_profile("alfworld"))
    assert grid == [(5, 9, "eval_in_distribution"), (6, 9, "eval_in_distribution")]


def test_eval_grid_rejects_unknown_split():
    with pytest.raises(ValueError, match="not valid for alfworld"):
        _eval_grid(parse(
            "eval", "--dataset", "alfworld", "--method", "grpo", "--student", "s",
            "--checkpoint", "/tmp/gtl-fixtures/checkpoints/m", "--splits", "bogus",
        ), get_profile("alfworld"))


def test_eval_command_sets_distinct_env_and_rollout_seed(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse(
        "eval", "--dataset", "alfworld", "--method", "grpo", "--student", "s",
        "--checkpoint", "/tmp/gtl-fixtures/checkpoints/m",
    )
    command, manifest = _build_command(args, 0, 2, "eval_in_distribution")
    assert "env.seed=0" in command
    assert "+actor_rollout_ref.rollout.seed=2" in command
    assert manifest["env_seed"] == 0
    assert manifest["rollout_seed"] == 2
    assert manifest["split"] == "eval_in_distribution"


def test_canonical_wandb_projects_are_pinned():
    """Golden: every wandb project a managed run may write to.

    Changing a name here means the existing history no longer accumulates, so it
    must be a deliberate edit to this list rather than a side effect.
    """
    assert {d: p.project for d, p in DATASET_PROFILES.items()} == {
        "alfworld": "gtl_alfworld",
        "webshop": "gtl_webshop",
        "sciworld": "gtl_sciworld",
    }
    assert {p.eval_project for p in DATASET_PROFILES.values()} == {
        "gtl_alfworld_eval",
        "gtl_webshop_eval",
        "gtl_sciworld_eval",
    }


def test_eval_logs_to_its_own_project(monkeypatch):
    """Eval must not land in the training project.

    An eval sweep is env_seeds x rollout_seeds x splits single-step runs, so
    sharing the training project would bury the training curves.
    """
    profile = DATASET_PROFILES["alfworld"]
    train = parse("train", "--dataset", "alfworld", "--method", "grpo", "--student", "s")
    assert f"trainer.project_name={profile.project}" in _build_command(train, 0)[0]

    ev = parse("eval", "--dataset", "alfworld", "--method", "grpo", "--student", "s",
               "--checkpoint", "/tmp/gtl-fixtures/checkpoints/m")
    command = _build_command(ev, 0, 0, "eval_in_distribution")[0]
    assert f"trainer.project_name={profile.eval_project}" in command
    assert profile.eval_project == f"{profile.project}_eval"


def test_alfworld_eval_sets_split_override(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse(
        "eval", "--dataset", "alfworld", "--method", "grpo", "--student", "s",
        "--checkpoint", "/tmp/gtl-fixtures/checkpoints/m",
    )
    command, _ = _build_command(args, 0, 0, "eval_out_of_distribution")
    assert "env.alfworld.eval_dataset=eval_out_of_distribution" in command


@pytest.mark.parametrize("split", ["eval_in_distribution", "eval_out_of_distribution"])
def test_sciworld_eval_sets_split_override(monkeypatch, split):
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse(
        "eval", "--dataset", "sciworld", "--method", "grpo", "--student", "s",
        "--checkpoint", "/tmp/gtl-fixtures/checkpoints/m",
    )
    command, _ = _build_command(args, 0, 0, split)
    assert f"env.sciworld.eval_dataset={split}" in command


def test_webshop_eval_has_no_split_override(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse(
        "eval", "--dataset", "webshop", "--method", "grpo", "--student", "s",
        "--checkpoint", "/tmp/gtl-fixtures/checkpoints/m",
    )
    command, _ = _build_command(args, 3, 0, "default")
    assert not any("eval_dataset" in value for value in command)


def test_eval_uses_microbatch_val_batch_size(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse(
        "eval", "--dataset", "alfworld", "--method", "grpo", "--student", "s",
        "--checkpoint", "/tmp/gtl-fixtures/checkpoints/m",
    )
    command, _ = _build_command(args, 0, 0, "eval_in_distribution")
    assert f"data.val_batch_size={get_profile('alfworld').val_micro_batch_size}" in command
    assert "trainer.val_only=true" in command
    # The microbatch default must survive the sciworld exception below.
    assert get_profile("alfworld").eval_val_batch_size is None


def test_sciworld_eval_uses_the_rlvmr_protocol(monkeypatch):
    """ScienceWorld eval must reproduce RLVMR's validation sample, not just its argv.

    RLVMR ships no eval entry point: their Table 1 numbers are the val readings of
    their own training run.  Matching their hyperparameters is not enough to be
    comparable, because the sample is decided by three things their shell script does
    not mention -- their variation-index ordering, their per-worker draw, and
    val_data_size=128 arriving as ONE batch.
    """
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse(
        "eval", "--dataset", "sciworld", "--method", "grpo", "--student", "s",
        "--checkpoint", "/tmp/gtl-fixtures/checkpoints/m",
    )
    command, manifest = _build_command(args, 0, 0, "seen")
    # One batch, not 4x32: under compat sampling the variations are drawn once per
    # reset, so microbatching would score the same 128 four times.
    assert "data.val_batch_size=128" in command
    assert get_profile("sciworld").eval_val_batch_size == 128
    assert f"env.sciworld.rlvmr_eval_compat={str(RLVMR_EVAL_COMPAT).lower()}" in command
    assert f"env.sciworld.rlvmr_val_pass={RLVMR_VAL_PASS}" in command
    assert manifest["resolved_config"]["eval_protocol"] == {
        "name": "rlvmr",
        "val_batch_size": 128,
        "rlvmr_val_pass": RLVMR_VAL_PASS,
    }


def test_sciworld_training_keeps_our_own_sampler(monkeypatch):
    """The compat keys are eval-only, and that scoping is load-bearing.

    Their per-worker draw (seed_i = seed + i over env_num*group_n workers) would put
    a GRPO group's 8 rollouts on 8 different tasks, so the group-relative baseline
    would become a cross-task one, and their index ordering would additionally shift
    every training draw.
    """
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse(
        "train", "--dataset", "sciworld", "--method", "grpo", "--student", "s",
    )
    command, manifest = _build_command(args, 0, 0, None)
    assert not any("rlvmr_eval_compat" in item for item in command)
    assert not any("rlvmr_val_pass" in item for item in command)
    assert manifest["resolved_config"]["eval_protocol"] is None


def test_other_datasets_never_see_the_rlvmr_protocol(monkeypatch):
    """The protocol is a ScienceWorld concept; leaking it would be a silent no-op key."""
    monkeypatch.setenv("WANDB_API_KEY", "key")
    for dataset, split in (("alfworld", "eval_in_distribution"), ("webshop", "default")):
        args = parse(
            "eval", "--dataset", dataset, "--method", "grpo", "--student", "s",
            "--checkpoint", "/tmp/gtl-fixtures/checkpoints/m",
        )
        command, manifest = _build_command(args, 0, 0, split)
        assert not any("rlvmr" in item for item in command)
        assert manifest["resolved_config"]["eval_protocol"] is None


def test_sciworld_eval_microbatch_override_still_wins(monkeypatch):
    """Keep the memory escape hatch, even though it leaves the RLVMR protocol.

    ``SciWorldEnvs.reset`` raises on the second reset under compat sampling, so this
    combination fails loudly at runtime rather than reporting a 4x-duplicated sample
    -- the flag stays available for a non-compat rerun, not as a quiet downgrade.
    """
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse(
        "eval", "--dataset", "sciworld", "--method", "grpo", "--student", "s",
        "--checkpoint", "/tmp/gtl-fixtures/checkpoints/m",
        "--val-micro-batch-size", "32",
    )
    command, _ = _build_command(args, 0, 0, "seen")
    assert "data.val_batch_size=32" in command


def test_eval_paths_group_cells_under_one_run(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse(
        "eval", "--dataset", "alfworld", "--method", "grpo", "--student", "student",
        "--checkpoint", "/tmp/gtl-fixtures/checkpoints/model", "--run-id", "eval-k3",
    )
    command, manifest = _build_command(args, 17, 0, "eval_in_distribution")
    assert manifest["output_dir"].endswith("/eval-k3/env-17/rollout-0/id")
    assert f"hydra.run.dir={manifest['output_dir']}/hydra" in command
    assert "hydra.output_subdir=.hydra" in command
    assert "hydra.job.chdir=false" in command


def test_checkpoint_eval_is_method_agnostic(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse(
        "eval", "--dataset", "webshop", "--method", "global-2", "--student", "base",
        "--checkpoint", "/tmp/gtl-fixtures/checkpoints/run/global_step_10/actor",
    )
    _require_common(args)
    command, _ = _build_command(args, 1000, 0, "default")
    assert "verl.trainer.main_ppo" in command
    # Eval applies no method-specific advantage/KL overrides.
    assert not any("algorithm.sod.opd_only" in value for value in command)
    assert not any("use_kl_loss" in value for value in command)
    assert not any("actor_rollout_ref.ref.model.path" in value for value in command)


# ---------------------------------------------------------------------------
# Legacy 8-GPU parameter alignment
# ---------------------------------------------------------------------------


def test_train_uses_legacy_8gpu_params(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse("train", "--dataset", "alfworld", "--method", "grpo", "--student", "student")
    command, _ = _build_command(args, 0)
    # mini=256/micro=32 are valid with train_batch_size=16 because the
    # multi-turn rollout flattens 16 x group(8)=128 trajectories across turns
    # (one actor row per turn), so the actor sees far more than 256 rows; verl's
    # train_batch_size >= mini guard is commented out.
    assert "actor_rollout_ref.actor.ppo_mini_batch_size=256" in command
    assert "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=32" in command
    assert "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32" in command
    assert "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32" in command
    assert "actor_rollout_ref.rollout.tensor_model_parallel_size=1" in command
    assert "actor_rollout_ref.rollout.gpu_memory_utilization=0.6" in command
    assert "actor_rollout_ref.rollout.enforce_eager=false" in command
    assert "actor_rollout_ref.rollout.free_cache_engine=false" in command
    assert "actor_rollout_ref.rollout.reuse_weights_across_turns=false" in command
    assert "actor_rollout_ref.ref.fsdp_config.param_offload=true" in command
    assert "algorithm.gamma=0.95" in command
    assert "env.alfworld.eval_dataset=eval_out_of_distribution" in command
    assert "data.max_response_length=512" in command


def test_train_alfworld_overrides_are_the_profile_not_the_launcher(monkeypatch):
    """The profile must not carry the single-GPU launcher values
    (mini=16/micro=8/logprob=16)."""
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse("train", "--dataset", "alfworld", "--method", "grpo", "--student", "student")
    command, _ = _build_command(args, 0)
    assert "actor_rollout_ref.actor.ppo_mini_batch_size=16" not in command
    assert "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8" not in command
    assert "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16" not in command
    assert "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16" not in command


def test_base_overrides_use_legacy_truncation_and_history():
    # Universal legacy resolved values shared by every dataset.
    assert "data.truncation=left" in BASE_OVERRIDES
    assert "data.truncation=error" not in BASE_OVERRIDES
    assert "env.history_length=2" in BASE_OVERRIDES


def test_train_command_carries_truncation_and_history(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse("train", "--dataset", "alfworld", "--method", "grpo", "--student", "student")
    command, _ = _build_command(args, 0)
    assert "data.truncation=left" in command
    assert "env.history_length=2" in command


def test_webshop_train_uses_legacy_canonical_params(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse("train", "--dataset", "webshop", "--method", "grpo", "--student", "student")
    command, _ = _build_command(args, 0)
    # The 8-GPU WebShop values.
    assert "actor_rollout_ref.actor.ppo_mini_batch_size=64" in command
    assert "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4" in command
    assert "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8" in command
    assert "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8" in command
    assert "actor_rollout_ref.rollout.tensor_model_parallel_size=2" in command
    assert "actor_rollout_ref.rollout.gpu_memory_utilization=0.45" in command
    assert "actor_rollout_ref.rollout.enforce_eager=false" in command
    assert "actor_rollout_ref.rollout.free_cache_engine=false" in command
    assert "actor_rollout_ref.rollout.reuse_weights_across_turns=false" in command
    assert "actor_rollout_ref.ref.fsdp_config.param_offload=true" in command
    assert "env.webshop.use_small=true" in command
    assert "env.webshop.human_goals=false" in command
    assert "data.max_prompt_length=4096" in command
    assert "data.max_response_length=1024" in command
    # WebShop gamma is not in the resolved legacy set; it must NOT be set to
    # 0.95 (it stays at the config default 1.0 unless a user overrides it).
    assert "algorithm.gamma=0.95" not in command


def test_sciworld_train_uses_rlvmr_reference_params(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse("train", "--dataset", "sciworld", "--method", "grpo", "--student", "student")
    command, _ = _build_command(args, 0)
    # Values from RLVMR's examples/grpo_trainer/run_sciworld.sh, the reference
    # configuration for this environment.  micro-batch and gpu_memory_utilization
    # are throughput-only knobs, matched to theirs so no row of the reference
    # configuration is left unmatched.
    assert "actor_rollout_ref.actor.ppo_mini_batch_size=256" in command
    assert "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16" in command
    assert "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16" in command
    assert "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16" in command
    assert "actor_rollout_ref.rollout.tensor_model_parallel_size=1" in command
    assert "actor_rollout_ref.rollout.gpu_memory_utilization=0.5" in command
    assert "actor_rollout_ref.rollout.enforce_eager=false" in command
    assert "actor_rollout_ref.rollout.free_cache_engine=false" in command
    assert "actor_rollout_ref.rollout.reuse_weights_across_turns=false" in command
    assert "actor_rollout_ref.ref.fsdp_config.param_offload=true" in command
    # RLVMR's run_sciworld.sh values.  At max_steps=30 the 512 response cap
    # inherited from the other profiles binds, and a truncated action draws the
    # invalid-action penalty, so this is a reward difference and not a padding one.
    assert "data.max_prompt_length=6000" in command
    assert "data.max_response_length=1024" in command
    # One JVM per env worker, so the CPU reservation must not stay at the base 0.1.
    assert "env.resources_per_worker.num_cpus=0.2" in command
    assert "env.sciworld.simplifications_preset=easy" in command
    # 'unseen' = RLVMR's level 1, the jar's test variations. RLVMR's run_sciworld.sh
    # sets generalization_level=0; levels 0 and 1 share one train set, so the label
    # only picks which partition the in-training val pass reports.  The reported
    # numbers come from the managed eval grid, which sweeps all three labels.
    assert "env.sciworld.eval_dataset=unseen" in command
    # RLVMR's SciWorldEnvironmentManager never passes history_length to
    # build_text_obs, so it uses that method's default of 2.
    assert "env.history_length=2" in command
    # The RLVMR script does not set gamma, so it stays at the config default
    # rather than inheriting ALFWorld's 0.95.
    assert "algorithm.gamma=0.95" not in command


def test_sciworld_disables_invalid_action_penalty(monkeypatch):
    """ScienceWorld must end up at RLVMR's False, overriding the base override.

    This is a REWARD difference, not a throughput knob. RLVMR's run_alfworld.sh sets
    use_invalid_action_penalty=True while its run_sciworld.sh sets False.  Our
    BASE_OVERRIDES carry the ALFWorld value, so the sciworld profile only wins if the
    profile list is emitted AFTER the base list (Hydra is last-wins); the assertion is
    on the last occurrence so an ordering change is caught, not just a missing token.
    """
    monkeypatch.setenv("WANDB_API_KEY", "key")
    flag = "actor_rollout_ref.actor.use_invalid_action_penalty"

    command, _ = _build_command(
        parse("train", "--dataset", "sciworld", "--method", "grpo", "--student", "student"), 0
    )
    emitted = [tok for tok in command if tok.startswith(flag + "=")]
    assert emitted, f"{flag} is not emitted at all"
    assert emitted[-1] == f"{flag}=false", f"last-wins value is {emitted[-1]!r}"

    # ALFWorld keeps RLVMR's True, so this is not a global change.
    alf, _ = _build_command(
        parse("train", "--dataset", "alfworld", "--method", "grpo", "--student", "student"), 0
    )
    assert [tok for tok in alf if tok.startswith(flag + "=")][-1] == f"{flag}=true"


def test_sciworld_env_step_limit_stays_above_max_steps(monkeypatch):
    """The JVM's own step budget must stay strictly ABOVE env.max_steps.

    RLVMR truncates at 30 in the rollout loop while leaving ScienceWorld's own
    limit at its default of 100, so 'done' only ever means genuine termination.
    Lowering the JVM limit to max_steps would make the env fire 'done' on
    truncation instead.
    """
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse("train", "--dataset", "sciworld", "--method", "grpo", "--student", "student")
    command, _ = _build_command(args, 0)
    assert "env.max_steps=30" in command
    assert "env.sciworld.env_step_limit=100" in command
    max_steps = int(next(c for c in command if c.startswith("env.max_steps=")).split("=", 1)[1])
    step_limit = int(next(
        c for c in command if c.startswith("env.sciworld.env_step_limit=")
    ).split("=", 1)[1])
    assert step_limit > max_steps


def test_sciworld_env_step_limit_absent_for_other_datasets(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "key")
    for dataset in ("alfworld", "webshop"):
        args = parse("train", "--dataset", dataset, "--method", "grpo", "--student", "student")
        command, _ = _build_command(args, 0)
        assert not any(c.startswith("env.sciworld.") for c in command)


def test_webshop_train_overrides_are_the_profile_not_the_launcher(monkeypatch):
    """The profile must not carry the single-GPU launcher WebShop values
    (micro=8/logprob=16/TP1/vLLM=0.6)."""
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse("train", "--dataset", "webshop", "--method", "grpo", "--student", "student")
    command, _ = _build_command(args, 0)
    assert "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8" not in command
    assert "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16" not in command
    assert "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16" not in command
    assert "actor_rollout_ref.rollout.tensor_model_parallel_size=1" not in command
    assert "actor_rollout_ref.rollout.gpu_memory_utilization=0.6" not in command


def test_webshop_train_max_response_length_1024(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse("train", "--dataset", "webshop", "--method", "grpo", "--student", "student")
    command, _ = _build_command(args, 0)
    assert "data.max_response_length=1024" in command


def test_user_hydra_override_takes_precedence():
    args = parse(
        "train", "--dataset", "alfworld", "--method", "grpo", "--student", "student",
        "hydra.run.dir=/tmp/gtl-fixtures/logs/custom-hydra",
    )
    command, _ = _build_command(args, 1)
    assert command[-1] == "hydra.run.dir=/tmp/gtl-fixtures/logs/custom-hydra"


# ---------------------------------------------------------------------------
# Preflight and merged-HF checkpoint validation
# ---------------------------------------------------------------------------


def test_is_merged_hf_checkpoint_valid(tmp_path):
    ckpt = tmp_path / "merged"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}")
    (ckpt / "model.safetensors").write_text("")
    ok, msg = _is_merged_hf_checkpoint(ckpt)
    assert ok and msg == ""


def test_is_merged_hf_checkpoint_rejects_sharded(tmp_path):
    ckpt = tmp_path / "global_step_10" / "actor"
    ckpt.mkdir(parents=True)
    (ckpt / "shard0.pt").write_text("")
    (ckpt / "shard1.pt").write_text("")
    # No config.json -> not a merged HF checkpoint.
    ok, msg = _is_merged_hf_checkpoint(ckpt)
    assert not ok
    assert "config.json" in msg


def test_is_merged_hf_checkpoint_rejects_config_without_weights(tmp_path):
    ckpt = tmp_path / "partial"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}")
    ok, msg = _is_merged_hf_checkpoint(ckpt)
    assert not ok
    assert "no model weights" in msg


def _seed_data_root(tmp_path, train_rows=16, test_rows=128):
    """Write placeholder parquets the way scripts/gtl/make_agent_data.py does.

    Real files rather than empty ones: preflight reads their row counts, since a
    row is an episode slot and the counts bound train/val batch size.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    data_root = tmp_path / "data" / "verl-agent" / "text"
    data_root.mkdir(parents=True)
    for name, rows in (("train.parquet", train_rows), ("test.parquet", test_rows)):
        pq.write_table(pa.table({"data_source": pa.array(["text"] * rows, pa.string())}), data_root / name)
    return data_root


def _seed_alfworld_assets(root, monkeypatch):
    """Lay out what `alfworld-download -f` writes, and point preflight at it."""
    data = root / "alfworld"
    for relative in ("json_2.1.1/train", "json_2.1.1/valid_seen", "json_2.1.1/valid_unseen"):
        (data / relative).mkdir(parents=True)
    (data / "logic").mkdir(parents=True)
    (data / "logic" / "alfred.pddl").write_text("(define (domain alfred))")
    (data / "logic" / "alfred.twl2").write_text("grammar")
    monkeypatch.setattr("gtl_runner.cli.ALFWORLD_DATA", data)
    return data


def _seed_webshop_assets(root, monkeypatch):
    """Lay out the manual catalog download plus a built Lucene index."""
    data = root / "webshop"
    data.mkdir(parents=True)
    for name in ("items_shuffle_1000.json", "items_ins_v2_1000.json", "items_human_ins.json"):
        (data / name).write_text("[]")
    index = data / "search_engine" / "indexes_1k"
    index.mkdir(parents=True)
    (index / "segments_1").write_text("")
    monkeypatch.setattr("gtl_runner.cli.WEBSHOP_DATA", data)
    monkeypatch.setattr("gtl_runner.cli.WEBSHOP_SEARCH_ENGINE", data / "search_engine")
    return data


def test_preflight_passes_for_valid_eval(tmp_path, monkeypatch):
    monkeypatch.setattr("gtl_runner.cli.GTL_ROOT", tmp_path)
    _seed_data_root(tmp_path)
    _seed_alfworld_assets(tmp_path, monkeypatch)
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}")
    (ckpt / "model.safetensors").write_text("")
    args = parse("eval", "--dataset", "alfworld", "--method", "grpo", "--student", "s",
                 "--checkpoint", str(ckpt))
    # Should not raise.
    _preflight(args, get_method("grpo"), get_profile("alfworld"))


def test_preflight_raises_on_sharded_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr("gtl_runner.cli.GTL_ROOT", tmp_path)
    _seed_data_root(tmp_path)
    ckpt = tmp_path / "global_step_10" / "actor"
    ckpt.mkdir(parents=True)
    (ckpt / "shard0.pt").write_text("")
    args = parse("eval", "--dataset", "alfworld", "--method", "grpo", "--student", "s",
                 "--checkpoint", str(ckpt))
    with pytest.raises(ValueError, match="config.json"):
        _preflight(args, get_method("grpo"), get_profile("alfworld"))


def test_preflight_raises_on_missing_student(tmp_path, monkeypatch):
    monkeypatch.setattr("gtl_runner.cli.GTL_ROOT", tmp_path)
    _seed_data_root(tmp_path)
    args = parse("train", "--dataset", "alfworld", "--method", "grpo", "--student", str(tmp_path / "missing"))
    with pytest.raises(ValueError, match="student model not found"):
        _preflight(args, get_method("grpo"), get_profile("alfworld"))


def test_preflight_raises_on_missing_data(tmp_path, monkeypatch):
    monkeypatch.setattr("gtl_runner.cli.GTL_ROOT", tmp_path)
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}")
    (ckpt / "model.safetensors").write_text("")
    args = parse("eval", "--dataset", "alfworld", "--method", "grpo", "--student", "s",
                 "--checkpoint", str(ckpt))
    with pytest.raises(ValueError, match="data file missing"):
        _preflight(args, get_method("grpo"), get_profile("alfworld"))


def test_preflight_raises_when_train_size_exceeds_episode_slots(tmp_path, monkeypatch):
    """--train-size above the parquet's row count empties veRL's train dataloader.

    It uses drop_last=True, so the failure is an opaque "Train dataloader is
    empty!" a minute into Ray startup.  Preflight should name the parquet instead.
    """
    monkeypatch.setattr("gtl_runner.cli.GTL_ROOT", tmp_path)
    _seed_data_root(tmp_path, train_rows=16)
    student = tmp_path / "student"
    student.mkdir()
    args = parse("train", "--dataset", "alfworld", "--method", "grpo",
                 "--student", str(student), "--train-size", "32")
    with pytest.raises(ValueError, match=r"16 episode slots but data\.train_batch_size=32"):
        _preflight(args, get_method("grpo"), get_profile("alfworld"))


def test_preflight_raises_when_eval_batch_exceeds_episode_slots(tmp_path, monkeypatch):
    """The val dataloader uses drop_last=False, so a short parquet silently
    evaluates fewer episodes than the run claims rather than failing.

    Two ways the eval batch can outgrow the parquet: an explicit
    --val-micro-batch-size, and a profile whose protocol is one 128-episode pass
    (ScienceWorld).  --val-size is not one of them; the eval path ignores it.
    """
    monkeypatch.setattr("gtl_runner.cli.GTL_ROOT", tmp_path)
    _seed_data_root(tmp_path, test_rows=64)
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}")
    (ckpt / "model.safetensors").write_text("")
    data_root = tmp_path / "data" / "verl-agent" / "text"

    args = parse("eval", "--dataset", "alfworld", "--method", "grpo", "--student", "s",
                 "--checkpoint", str(ckpt), "--val-micro-batch-size", "128")
    with pytest.raises(ValueError, match=r"64 episode slots but data\.val_batch_size=128"):
        _require_episode_slots(args, get_profile("alfworld"), data_root)

    args = parse("eval", "--dataset", "sciworld", "--method", "grpo", "--student", "s",
                 "--checkpoint", str(ckpt))
    assert get_profile("sciworld").eval_val_batch_size == 128
    with pytest.raises(ValueError, match=r"64 episode slots but data\.val_batch_size=128"):
        _require_episode_slots(args, get_profile("sciworld"), data_root)

    # --val-size is ignored on the eval path, so it cannot outgrow the parquet.
    args = parse("eval", "--dataset", "alfworld", "--method", "grpo", "--student", "s",
                 "--checkpoint", str(ckpt), "--val-size", "128")
    _require_episode_slots(args, get_profile("alfworld"), data_root)


def test_preflight_accepts_default_episode_slots(tmp_path, monkeypatch):
    """make_agent_data.py's defaults must cover every profile's own sizes."""
    monkeypatch.setattr("gtl_runner.cli.GTL_ROOT", tmp_path)
    _seed_data_root(tmp_path)
    student = tmp_path / "student"
    student.mkdir()
    for dataset in ("alfworld", "webshop", "sciworld"):
        profile = get_profile(dataset)
        assert profile.train_size <= 16 and profile.val_size <= 128, dataset
        args = parse("train", "--dataset", dataset, "--method", "grpo", "--student", str(student))
        _require_episode_slots(args, profile, tmp_path / "data" / "verl-agent" / "text")


def test_require_asset_rejects_external_symlink(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    external = tmp_path / "external.parquet"
    external.write_text("data")
    link = root / "train.parquet"
    link.symlink_to(external)
    with pytest.raises(ValueError, match="resolves outside GTL_ROOT"):
        require_asset(link, root, "train data")


def test_require_asset_allows_explicit_external_symlink(tmp_path, capsys):
    root = tmp_path / "root"
    root.mkdir()
    external = tmp_path / "external.parquet"
    external.write_text("data")
    link = root / "train.parquet"
    link.symlink_to(external)
    require_asset(link, root, "train data", allow_external=True)
    assert "explicit external asset" in capsys.readouterr().err


def test_preflight_rejects_external_student(tmp_path, monkeypatch):
    monkeypatch.setattr("gtl_runner.cli.GTL_ROOT", tmp_path / "root")
    root = tmp_path / "root"
    _seed_data_root(root)
    external = tmp_path / "model"
    external.mkdir()
    args = parse("train", "--dataset", "alfworld", "--method", "grpo", "--student", str(external))
    with pytest.raises(ValueError, match="student model resolves outside"):
        _preflight(args, get_method("grpo"), get_profile("alfworld"))


def test_preflight_allows_external_student_when_explicit(tmp_path, monkeypatch):
    monkeypatch.setattr("gtl_runner.cli.GTL_ROOT", tmp_path / "root")
    root = tmp_path / "root"
    _seed_data_root(root)
    _seed_alfworld_assets(root, monkeypatch)
    external = tmp_path / "model"
    external.mkdir()
    args = parse(
        "train", "--dataset", "alfworld", "--method", "grpo", "--student", str(external),
        "--allow-external-assets",
    )
    _preflight(args, get_method("grpo"), get_profile("alfworld"))


def test_preflight_raises_on_missing_alfworld_game_files(tmp_path, monkeypatch):
    """`alfworld-download -f` output is not implied by an importable package."""
    monkeypatch.setattr("gtl_runner.cli.GTL_ROOT", tmp_path)
    _seed_data_root(tmp_path)
    monkeypatch.setattr("gtl_runner.cli.ALFWORLD_DATA", tmp_path / "alfworld")
    student = tmp_path / "student"
    student.mkdir()
    args = parse("train", "--dataset", "alfworld", "--method", "grpo", "--student", str(student))
    with pytest.raises(ValueError, match="ALFWorld game files missing"):
        _preflight(args, get_method("grpo"), get_profile("alfworld"))


def test_preflight_raises_on_missing_webshop_human_instructions(tmp_path, monkeypatch):
    """items_human_ins.json is opened unconditionally, so it is not optional."""
    monkeypatch.setattr("gtl_runner.cli.GTL_ROOT", tmp_path)
    _seed_data_root(tmp_path)
    data = _seed_webshop_assets(tmp_path, monkeypatch)
    (data / "items_human_ins.json").unlink()
    student = tmp_path / "student"
    student.mkdir()
    args = parse("train", "--dataset", "webshop", "--method", "grpo", "--student", str(student))
    with pytest.raises(ValueError, match="items_human_ins.json"):
        _preflight(args, get_method("grpo"), get_profile("webshop"))


def test_preflight_raises_on_missing_webshop_index(tmp_path, monkeypatch):
    monkeypatch.setattr("gtl_runner.cli.GTL_ROOT", tmp_path)
    _seed_data_root(tmp_path)
    data = _seed_webshop_assets(tmp_path, monkeypatch)
    (data / "search_engine" / "indexes_1k" / "segments_1").unlink()
    student = tmp_path / "student"
    student.mkdir()
    args = parse("train", "--dataset", "webshop", "--method", "grpo", "--student", str(student))
    with pytest.raises(ValueError, match="build_webshop_index.py"):
        _preflight(args, get_method("grpo"), get_profile("webshop"))


def test_preflight_accepts_seeded_webshop_assets(tmp_path, monkeypatch):
    monkeypatch.setattr("gtl_runner.cli.GTL_ROOT", tmp_path)
    _seed_data_root(tmp_path)
    _seed_webshop_assets(tmp_path, monkeypatch)
    student = tmp_path / "student"
    student.mkdir()
    args = parse("train", "--dataset", "webshop", "--method", "grpo", "--student", str(student))
    # Should not raise.
    _preflight(args, get_method("grpo"), get_profile("webshop"))


def _seed_sciworld_idx(root, *, rlvmr):
    idx_dir = root / "agent_system/environments/env_package/sciworld/variations_idx"
    idx_dir.mkdir(parents=True)
    for level in (0, 1, 2):
        (idx_dir / f"L{level}_idx.json").write_text("{}")
    if rlvmr:
        (idx_dir / "rlvmr_reference").mkdir()
        for level in (0, 1, 2):
            (idx_dir / "rlvmr_reference" / f"L{level}_idx.json").write_text("{}")
    return idx_dir


def test_preflight_raises_when_rlvmr_reference_missing_on_eval(tmp_path, monkeypatch):
    """Eval defaults to RLVMR ordering, which reads an index we do not ship."""
    pytest.importorskip("scienceworld")
    monkeypatch.setattr("gtl_runner.cli.GTL_ROOT", tmp_path)
    monkeypatch.setattr("gtl_runner.cli.shutil.which", lambda _: "/usr/bin/java")
    _seed_data_root(tmp_path)
    _seed_sciworld_idx(tmp_path, rlvmr=False)
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}")
    (ckpt / "model.safetensors").write_text("")
    args = parse("eval", "--dataset", "sciworld", "--method", "grpo", "--student", "s",
                 "--checkpoint", str(ckpt))
    with pytest.raises(ValueError, match="RLVMR reference index missing"):
        _preflight(args, get_method("grpo"), get_profile("sciworld"))


def test_preflight_does_not_require_rlvmr_reference_on_train(tmp_path, monkeypatch):
    """Training reads the jar-derived index only, so the reference stays optional."""
    pytest.importorskip("scienceworld")
    monkeypatch.setattr("gtl_runner.cli.GTL_ROOT", tmp_path)
    monkeypatch.setattr("gtl_runner.cli.shutil.which", lambda _: "/usr/bin/java")
    _seed_data_root(tmp_path)
    _seed_sciworld_idx(tmp_path, rlvmr=False)
    student = tmp_path / "student"
    student.mkdir()
    args = parse("train", "--dataset", "sciworld", "--method", "grpo", "--student", str(student))
    # Should not raise.
    _preflight(args, get_method("grpo"), get_profile("sciworld"))


# ---------------------------------------------------------------------------
# Prepare and resolved config / provenance
# ---------------------------------------------------------------------------


def test_prepare_creates_checkpoint_directory(tmp_path, monkeypatch):
    monkeypatch.setattr("gtl_runner.cli.GTL_ROOT", tmp_path)
    args = parse("train", "--dataset", "alfworld", "--method", "grpo", "--student", "student")
    checkpoint = tmp_path / "checkpoints" / "runner-test-create"
    output = tmp_path / "logs" / "runner-test-create"
    trajectory = tmp_path / "trajectories" / "runner-test-create"
    manifest = {
        "checkpoint_dir": str(checkpoint),
        "output_dir": str(output),
        "trajectory_dir": str(trajectory),
        "argv": ["python"],
    }
    _prepare(args, manifest)
    assert checkpoint.is_dir()
    assert (output / "run_config.json").is_file()
    assert (output / "RUN_ARGV.txt").is_file()


def test_nonempty_run_requires_new_run_id(tmp_path, monkeypatch):
    monkeypatch.setattr("gtl_runner.cli.GTL_ROOT", tmp_path)
    args = parse("train", "--dataset", "alfworld", "--method", "grpo", "--student", "student")
    checkpoint = tmp_path / "checkpoints" / "runner-test-nonempty"
    output = tmp_path / "logs" / "runner-test-nonempty"
    trajectory = tmp_path / "trajectories" / "runner-test-nonempty"
    checkpoint.mkdir(parents=True)
    (checkpoint / "marker").write_text("x")
    manifest = {
        "checkpoint_dir": str(checkpoint),
        "output_dir": str(output),
        "trajectory_dir": str(trajectory),
        "argv": ["python"],
    }
    with pytest.raises(FileExistsError, match="new --run-id"):
        _prepare(args, manifest)


def test_resolved_config_and_provenance_are_written(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse(
        "train", "--dataset", "alfworld", "--method", "grpo", "--student", "student",
        "actor_rollout_ref.actor.kl_loss_coef=0.05",
    )
    _, manifest = _build_command(args, 0)
    resolved = manifest["resolved_config"]
    assert resolved["dataset_profile"]["max_response_length"] == 512
    assert resolved["dataset_profile"]["train_overrides"]
    assert resolved["method"]["kl_overrides"] == list(METHODS["grpo"].kl_overrides)
    assert resolved["action_profile"] == list(ALF_ACTION_LIST)
    assert resolved["user_overrides"] == ["actor_rollout_ref.actor.kl_loss_coef=0.05"]
    prov = manifest["provenance"]
    assert "hostname" in prov and prov["hostname"] is None and "timestamp" in prov and "gtl_root" in prov


# ---------------------------------------------------------------------------
# Timestamped run identities: non-overwriting layout and lifecycle metadata
# ---------------------------------------------------------------------------


def test_default_run_id_is_timestamped_and_seeded():
    now = datetime(2024, 1, 2, 12, 34, 56, tzinfo=timezone.utc)
    run_id = _default_run_id("train", 3, now)
    assert run_id.startswith("train-20240102T123456Z-s3-")
    assert _RUN_ID_PATTERN.fullmatch(run_id)


def test_resolve_run_id_rejects_invalid_characters():
    args = parse("train", "--dataset", "alfworld", "--method", "grpo", "--student", "s",
                 "--run-id", "bad id/with slash")
    with pytest.raises(ValueError, match="letters, digits"):
        _resolve_run_id(args)


def test_resume_requires_explicit_run_id():
    args = parse("train", "--dataset", "alfworld", "--method", "grpo", "--student", "s", "--resume")
    with pytest.raises(ValueError, match="--resume requires"):
        _require_common(args)


def test_train_paths_use_run_id_not_seed(monkeypatch):
    tmp_root = __import__("pathlib").Path("/tmp/gtl-runid-test")
    monkeypatch.setattr("gtl_runner.cli.GTL_ROOT", tmp_root)
    monkeypatch.setattr("gtl_runner.cli.LOG_ROOT", tmp_root / "logs")
    monkeypatch.setattr("gtl_runner.cli.TRAJECTORY_ROOT", tmp_root / "trajectories")
    monkeypatch.setattr("gtl_runner.cli.CKPT_ROOT", ckpt_root := __import__("pathlib").Path("/tmp/gtl-ckpt-test"))
    args = parse("train", "--dataset", "alfworld", "--method", "grpo", "--student", "student",
                 "--run-id", "run-abc")
    ckpt, output, trajectory = _paths(args, 0, 0, None)
    # Each root is independently overridable (GTL_CHECKPOINT_ROOT / GTL_LOG_ROOT /
    # GTL_TRAJECTORY_ROOT); the defaults keep logs and trajectories under GTL_ROOT.
    assert ckpt == ckpt_root / "alfworld/grpo/student/teacher-none/run-abc"
    assert output == tmp_root / "logs/alfworld/grpo/student/teacher-none/run-abc"
    assert trajectory == tmp_root / "trajectories/alfworld/grpo/student/teacher-none/run-abc"


def test_checkpoint_root_defaults_to_env(monkeypatch):
    """GTL_CHECKPOINT_ROOT is the knob scripts/gtl_env.sh sets."""
    assert CKPT_ROOT == Path(
        os.environ.get("GTL_CHECKPOINT_ROOT", GTL_ROOT / "checkpoints")
    ).resolve()


def test_resume_falls_back_to_pre_split_checkpoint_root(tmp_path, monkeypatch):
    """A run started before the CKPT_ROOT split must not silently restart at 0."""
    monkeypatch.setattr("gtl_runner.cli.GTL_ROOT", tmp_path)
    monkeypatch.setattr("gtl_runner.cli.LOG_ROOT", tmp_path / "logs")
    monkeypatch.setattr("gtl_runner.cli.TRAJECTORY_ROOT", tmp_path / "trajectories")
    monkeypatch.setattr("gtl_runner.cli.LEGACY_CKPT_ROOT", legacy := tmp_path / "checkpoints")
    monkeypatch.setattr("gtl_runner.cli.CKPT_ROOT", tmp_path / "ext" / "checkpoints")
    identity = "alfworld/grpo/student/teacher-none/run-old"
    (legacy / identity / "global_step_40").mkdir(parents=True)
    args = parse("train", "--dataset", "alfworld", "--method", "grpo", "--student", "student",
                 "--run-id", "run-old", "--resume")
    ckpt, _, _ = _paths(args, 0, 0, None)
    assert ckpt == legacy / identity
    # Without --resume the new root wins even when the legacy tree has content.
    fresh = parse("train", "--dataset", "alfworld", "--method", "grpo", "--student", "student",
                  "--run-id", "run-old")
    assert _paths(fresh, 0, 0, None)[0] == tmp_path / "ext" / "checkpoints" / identity


def test_two_default_runs_do_not_collide(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "key")
    a = parse("train", "--dataset", "alfworld", "--method", "grpo", "--student", "student")
    a.run_id = _default_run_id("train", 0, datetime(2000, 1, 1, 1, 0, 0, tzinfo=timezone.utc))
    b = parse("train", "--dataset", "alfworld", "--method", "grpo", "--student", "student")
    b.run_id = _default_run_id("train", 0, datetime(2000, 1, 1, 2, 0, 0, tzinfo=timezone.utc))
    _, manifest_a = _build_command(a, 0)
    _, manifest_b = _build_command(b, 0)
    assert manifest_a["checkpoint_dir"] != manifest_b["checkpoint_dir"]


def test_resume_reuses_existing_run(tmp_path, monkeypatch):
    monkeypatch.setattr("gtl_runner.cli.GTL_ROOT", tmp_path)
    args = parse("train", "--dataset", "alfworld", "--method", "grpo", "--student", "student",
                 "--run-id", "run-resume", "--resume")
    checkpoint = tmp_path / "checkpoints" / "run-resume"
    checkpoint.mkdir(parents=True)
    (checkpoint / "global_step_1").write_text("x")
    manifest = {
        "checkpoint_dir": str(checkpoint),
        "output_dir": str(tmp_path / "logs" / "run-resume"),
        "trajectory_dir": str(tmp_path / "trajectories" / "run-resume"),
        "argv": ["python"],
    }
    # Existing non-empty checkpoint is accepted for resume rather than rejected.
    _prepare(args, manifest)
    assert (tmp_path / "logs" / "run-resume" / "run_config.json").is_file()


def test_run_status_records_start_and_finish(tmp_path):
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    status = _run_command(["true"], output_dir, os.environ.copy(), started_at="2024-01-02T00:00:00Z")
    assert status["status"] == "succeeded"
    assert status["started_at"] == "2024-01-02T00:00:00Z"
    assert "finished_at" in status and "duration_seconds" in status
    written = json.loads((output_dir / "run_status.json").read_text())
    assert written["returncode"] == 0 and written["status"] == "succeeded"


def test_eval_paths_use_run_id_without_seed_fallback(monkeypatch):
    root = __import__("pathlib").Path("/tmp/gtl-eval-runid")
    monkeypatch.setattr("gtl_runner.cli.GTL_ROOT", root)
    monkeypatch.setattr("gtl_runner.cli.EVALUATION_ROOT", root / "evaluations")
    args = parse("eval", "--dataset", "alfworld", "--method", "grpo", "--student", "s",
                 "--checkpoint", "/tmp/gtl-eval-runid/checkpoints/m", "--run-id", "eval-run")
    _, output_dir, _ = _paths(args, 0, 1, "eval_in_distribution")
    assert "/eval-run/env-0/rollout-1/id" in str(output_dir)


# ---------------------------------------------------------------------------
# Aggregation: mean / sample SD / SEM / axes / failed cells
# ---------------------------------------------------------------------------


def test_eval_aggregation_writes_mean_sample_sd_sem_axes_and_failures(tmp_path, monkeypatch):
    monkeypatch.setattr("gtl_runner.cli.GTL_ROOT", tmp_path)
    args = parse(
        "eval", "--dataset", "alfworld", "--method", "grpo", "--student", "student",
        "--checkpoint", str(tmp_path / "checkpoint"), "--seed", "3",
    )
    summary_dir = tmp_path / "evaluations" / "identity" / "run-id"
    summary_dir.mkdir(parents=True)
    cells = [
        ("env-0", "rollout-0", "id", 0, 0.25),
        ("env-0", "rollout-1", "id", 0, 0.75),
        ("env-0", "rollout-2", "id", 9, None),
    ]
    manifests = []
    statuses = []
    for env, rollout, split, rc, score in cells:
        out = summary_dir / env / rollout / ("id" if split == "id" else "ood")
        out.mkdir(parents=True)
        if score is not None:
            (out / "metrics.json").write_text(json.dumps({"val/score": score}))
        manifests.append({"output_dir": str(out), "env_seed": int(env.split("-")[1]),
                          "rollout_seed": int(rollout.split("-")[1]), "split": split})
        statuses.append({"returncode": rc})

    returned = _aggregate_evaluations(args, manifests, statuses, summary_dir)
    assert returned == summary_dir
    summary = json.loads((summary_dir / "summary.json").read_text())

    assert summary["axes"] == ["env_seed", "rollout_seed", "split"]
    assert summary["expected_cells"] == 3
    assert summary["completed_cells"] == 2
    assert summary["complete"] is False
    stats = summary["metrics"]["val/score"]
    assert stats["count"] == 2
    assert stats["mean"] == 0.5
    assert stats["sample_sd"] == pytest.approx(0.3535533905932738)
    assert stats["sem"] == pytest.approx(0.3535533905932738 / (2 ** 0.5))
    # Failed cell preserved.
    failed = [c for c in summary["per_cell"] if c["returncode"] != 0]
    assert len(failed) == 1 and failed[0]["error"]
    assert (summary_dir / "per_cell.tsv").is_file()
    # Per-axis breakdown present.
    assert "split" in summary["per_axis"]
    assert "id" in summary["per_axis"]["split"]
    assert "val/score" in summary["per_axis"]["split"]["id"]


def test_eval_aggregation_rejects_empty_manifests(tmp_path, monkeypatch):
    monkeypatch.setattr("gtl_runner.cli.GTL_ROOT", tmp_path)
    args = parse("eval", "--dataset", "alfworld", "--method", "grpo", "--student", "s",
                 "--checkpoint", str(tmp_path / "c"))
    with pytest.raises(ValueError, match="no evaluation"):
        _aggregate_evaluations(args, [], [], tmp_path / "summary")


# ---------------------------------------------------------------------------
# teacher_score is a measurement, not a method constant
#
# p_T sets the zero point of the gate q_t = max(1 - p_S,t / p_T, 0) and is a
# property of the teacher checkpoint, so it is supplied per run and never
# defaulted or hard-coded by a method.
# ---------------------------------------------------------------------------

ALF_TEACHER = "/tmp/gtl-fixtures/models/alfworld-teacher"
WS_TEACHER = "/tmp/gtl-fixtures/models/webshop-teacher"

GTL_METHODS = sorted(
    method_id
    for method_id, method in METHODS.items()
    if any(o.startswith("+algorithm.gtl.enable=true") for o in method.overrides)
)


def _gtl_train_command(monkeypatch, dataset, method_id, teacher, *overrides):
    monkeypatch.setenv("WANDB_API_KEY", "key")
    # Methods that gate on the outcome gap refuse to build a command without a
    # measured p_T; the baselines reject the flag outright.  Supplying it only
    # where it is read keeps every call site of this helper honest.
    supplied = ("--teacher-score", "0.7") if method_id in GTL_METHODS else ()
    args = parse("train", "--dataset", dataset, "--method", method_id,
                 "--student", "student", "--teacher", teacher,
                 *supplied, *overrides)
    _require_common(args)
    command, _ = _build_command(args, 0)
    return command


def test_no_method_hardcodes_teacher_score():
    """It depends on the teacher checkpoint, so no method constant can be right."""
    for method_id, method in METHODS.items():
        offenders = [o for o in method.overrides if "gtl.teacher_score" in o]
        assert not offenders, f"{method_id} hard-codes {offenders}"


@pytest.mark.parametrize("method_id", GTL_METHODS)
def test_gtl_methods_forward_the_supplied_teacher_score(monkeypatch, method_id):
    command = _gtl_train_command(monkeypatch, "alfworld", method_id, ALF_TEACHER)
    assert "+algorithm.gtl.teacher_score=0.7" in command


def test_non_gtl_method_gets_no_teacher_score(monkeypatch):
    command = _gtl_train_command(monkeypatch, "alfworld", "grpo", ALF_TEACHER)
    assert not any("gtl.teacher_score" in value for value in command)


def test_missing_teacher_score_is_a_loud_error(monkeypatch):
    """A wrong teacher_score does not crash at runtime, so it must fail here."""
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse("train", "--dataset", "alfworld", "--method", "global-2",
                 "--student", "student", "--teacher", ALF_TEACHER)
    _require_common(args)
    with pytest.raises(ValueError, match="requires --teacher-score"):
        _build_command(args, 0)


@pytest.mark.parametrize("value", ["0", "-0.1", "1.5"])
def test_teacher_score_must_be_a_success_rate(value):
    """p_T is a measured success rate; the controller rejects anything else."""
    args = parse("train", "--dataset", "alfworld", "--method", "global-2",
                 "--student", "student", "--teacher", ALF_TEACHER,
                 "--teacher-score", value)
    with pytest.raises(ValueError, match=r"must be in \(0, 1\]"):
        _require_common(args)


@pytest.mark.parametrize("command,method_id", [
    ("train", "grpo"),          # no teacher at all
    ("train", "sod"),           # a teacher, but a fixed weight that never reads p_T
    ("eval", "global-2"),       # val_only applies no advantage schedule
])
def test_teacher_score_is_refused_where_nothing_reads_it(command, method_id):
    """A silently ignored p_T reads as configured and is not."""
    extra = ("--checkpoint", "/tmp/gtl-fixtures/models/ck") if command == "eval" else ()
    args = parse(command, "--dataset", "alfworld", "--method", method_id,
                 "--student", "student", "--teacher", ALF_TEACHER,
                 "--teacher-score", "0.7", *extra)
    with pytest.raises(ValueError, match="only read by training runs"):
        _require_common(args)


@pytest.mark.parametrize("prefix", ["+", "++"])
def test_explicit_hydra_override_wins_and_needs_no_flag(monkeypatch, prefix):
    """An explicit override must not also demand the flag it supersedes."""
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse("train", "--dataset", "alfworld", "--method", "global-2",
                 "--student", "student", "--teacher", ALF_TEACHER,
                 f"{prefix}algorithm.gtl.teacher_score=0.9")
    _require_common(args)
    command, _ = _build_command(args, 0)
    supplied = [v for v in command if "gtl.teacher_score" in v]
    assert supplied == [f"{prefix}algorithm.gtl.teacher_score=0.9"]
