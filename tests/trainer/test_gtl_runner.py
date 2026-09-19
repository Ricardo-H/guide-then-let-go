import json
import re
from datetime import datetime, timezone
import os
from pathlib import Path

import pytest

from gtl_runner import teacher_scores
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


def test_single_grpo_method_guards_zero_variance_groups(monkeypatch):
    # There is exactly one GRPO method, and it zeroes the advantage of a group
    # whose reward std collapses (otherwise a per-row penalty divided by
    # epsilon=1e-6 explodes to O(1e5)).  The divide-by-std formula is untouched
    # for every non-degenerate group, so this stays GRPO and not Dr.GRPO.
    assert "grpo_zvar" not in METHODS
    assert "algorithm.zero_variance_advantage=true" in METHODS["grpo"].overrides
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse("train", "--dataset", "alfworld", "--method", "grpo", "--student", "student")
    _require_common(args)
    command, _ = _build_command(args, 0)
    assert "algorithm.zero_variance_advantage=true" in command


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
    # atod reads its skills under algorithm.atod, not algorithm.sod.
    assert any("+algorithm.atod.skills_dir=" in value for value in command)
    assert not any("+algorithm.sod.skills_dir=" in value for value in command)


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
    assert any("+algorithm.sod.skills_dir=" in value for value in command)


def test_teacher_baselines_receive_no_teacher_score(monkeypatch):
    # teacher_score is the measured success rate feeding global-2's outcome-gap
    # gate.  The fixed-weight / fixed-schedule baselines never read it, so
    # appending one would be a silent, meaningless config under their runs.
    for method_id in ("grpo_opd", "sod", "atod"):
        command = _gtl_train_command(monkeypatch, "alfworld", method_id, ALF_TEACHER)
        assert not any("gtl.teacher_score" in value for value in command), method_id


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
        "train", "--dataset", "search", "--method", "grpo", "--student", "student",
        "--gpus", "3",
    )
    with pytest.raises(ValueError, match=r"--train-size \(128\)"):
        _require_common(args)


def test_legacy_loss_space_opd_id_stays_unregistered():
    # ``pure_opd`` denoted a loss-space KD objective in the legacy project.
    # The advantage-space baseline is registered as ``grpo_opd`` instead, so
    # the two unlike algorithms can never be referenced by the same name.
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
    assert "+algorithm.sod.use_external_teacher=true" in shared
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

    ``unseen_task`` is a valid split but not a default one.  The label selects the
    TRAINING partition as well as the eval partition, so a task-level generalisation
    number only means anything for a checkpoint trained on unseen_task's own 19 tasks.
    Our teachers train on all 29, so that cell would report held-out *variations* of
    tasks the model has trained on while looking like an L2 number.  RLVMR trains one
    run per level for exactly this reason.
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
    not 29).  A rename that silently shifted a label onto a different level would
    change what the run trains on, so pin the mapping.  The aliases stay accepted
    so a run launched before the rename is still replayable from the string
    recorded in its RUN_ARGV.txt.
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
    """Golden: the six wandb projects every managed run may write to.

    Project names drifted twice before this test existed -- ``atod_alfworld`` vs a
    bare ``alfworld``, ``search-qa`` vs ``atod_search`` -- and the 2026-09-17
    audit found 139 runs scattered over five projects with 108 of them filed
    against a name their own config did not declare.  Changing a name here means
    the existing history no longer accumulates, so it must be a deliberate edit
    to this list rather than a side effect.
    """
    assert {d: p.project for d, p in DATASET_PROFILES.items()} == {
        "alfworld": "opd2_alfworld",
        "webshop": "opd2_webshop",
        "search": "opd2_search",
        "sciworld": "opd2_sciworld",
    }
    assert {p.eval_project for p in DATASET_PROFILES.values()} == {
        "opd2_alfworld_eval",
        "opd2_webshop_eval",
        "opd2_search_eval",
        "opd2_sciworld_eval",
    }


def test_eval_logs_to_its_own_project(monkeypatch):
    """Eval must not land in the training project.

    An eval sweep is env_seeds x rollout_seeds x splits single-step runs, so
    sharing the training project buries the curves (the legacy alfworld project
    ended up 30 eval runs to 40 training ones).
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


def test_sciworld_eval_uses_the_rlvmr_caliber(monkeypatch):
    """ScienceWorld eval must reproduce RLVMR's validation sample, not just its argv.

    RLVMR ships no eval entry point: their Table 1 numbers are the val readings of
    their own training run.  Matching their hyperparameters is not enough to be
    comparable, because the sample is decided by three things their shell script does
    not mention -- their variation-index ordering, their per-worker draw, and
    val_data_size=128 arriving as ONE batch.  Ours differed on all three, and the
    result was two numbers with 9 of 128 questions in common being read side by side.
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
    assert manifest["resolved_config"]["eval_caliber"] == {
        "name": "rlvmr",
        "val_batch_size": 128,
        "rlvmr_val_pass": RLVMR_VAL_PASS,
    }


def test_sciworld_training_keeps_our_own_sampler(monkeypatch):
    """The compat keys are eval-only, and that scoping is load-bearing.

    Their per-worker draw would put a GRPO group's 8 rollouts on 8 different tasks
    (verified against their code: seed_i = seed + i over env_num*group_n workers), so
    the group-relative baseline would become a cross-task one.  Their index ordering
    would additionally shift every training draw, invalidating every measured p_T.
    """
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse(
        "train", "--dataset", "sciworld", "--method", "grpo", "--student", "s",
    )
    command, manifest = _build_command(args, 0, 0, None)
    assert not any("rlvmr_eval_compat" in item for item in command)
    assert not any("rlvmr_val_pass" in item for item in command)
    assert manifest["resolved_config"]["eval_caliber"] is None


def test_other_datasets_never_see_the_rlvmr_caliber(monkeypatch):
    """The caliber is a ScienceWorld concept; leaking it would be a silent no-op key."""
    monkeypatch.setenv("WANDB_API_KEY", "key")
    for dataset, split in (("alfworld", "eval_in_distribution"), ("webshop", "default")):
        args = parse(
            "eval", "--dataset", dataset, "--method", "grpo", "--student", "s",
            "--checkpoint", "/tmp/gtl-fixtures/checkpoints/m",
        )
        command, manifest = _build_command(args, 0, 0, split)
        assert not any("rlvmr" in item for item in command)
        assert manifest["resolved_config"]["eval_caliber"] is None


def test_sciworld_eval_microbatch_override_still_wins(monkeypatch):
    """Keep the memory escape hatch, even though it leaves the RLVMR caliber.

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
    # Stable resolved legacy values for the ALFWorld formal GRPO run.
    # mini=256/micro=32 are valid with train_batch_size=16 because the
    # multi-turn rollout flattens 16 x group(8)=128 trajectories across turns
    # (one actor row per turn), so the actor sees far more than 256 rows; verl's
    # train_batch_size >= mini guard is commented out and the legacy grpo_opsd
    # /gigpo scripts used train=16 + mini=256 together.
    assert "actor_rollout_ref.actor.ppo_mini_batch_size=256" in command
    assert "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=32" in command
    assert "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32" in command
    assert "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32" in command
    assert "actor_rollout_ref.rollout.tensor_model_parallel_size=1" in command
    assert "actor_rollout_ref.rollout.gpu_memory_utilization=0.6" in command
    assert "actor_rollout_ref.rollout.enforce_eager=false" in command
    assert "actor_rollout_ref.rollout.free_cache_engine=false" in command
    assert "actor_rollout_ref.rollout.reuse_weights_across_turns=true" in command
    assert "actor_rollout_ref.ref.fsdp_config.param_offload=true" in command
    assert "algorithm.gamma=0.95" in command
    assert "env.alfworld.eval_dataset=eval_out_of_distribution" in command
    assert "data.max_response_length=512" in command


def test_train_alfworld_legacy_overrides_are_current_not_run_formal(monkeypatch):
    """The profile must NOT regress to the legacy launcher's
    values (mini=16/micro=8/logprob=16) which the refactor wrongly copied."""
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
    # Stable resolved legacy values for the WebShop formal GRPO run.
    assert "actor_rollout_ref.actor.ppo_mini_batch_size=64" in command
    assert "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4" in command
    assert "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8" in command
    assert "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8" in command
    assert "actor_rollout_ref.rollout.tensor_model_parallel_size=2" in command
    assert "actor_rollout_ref.rollout.gpu_memory_utilization=0.45" in command
    assert "actor_rollout_ref.rollout.enforce_eager=false" in command
    assert "actor_rollout_ref.rollout.free_cache_engine=false" in command
    assert "actor_rollout_ref.rollout.reuse_weights_across_turns=true" in command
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
    # configuration for this environment. OPID ships a modified fork; where the two
    # disagree we follow RLVMR, since that is what its published numbers used.
    # micro-batch and gpu_memory_utilization are throughput-only knobs and used to
    # carry ALFWorld's 32 / 0.6; the probe measured RLVMR's 16 / 0.5 as
    # indistinguishable (67.0s vs 66.6s per step, 10-13% step-to-step spread), so they
    # are matched too and no row of the SOURCE.md settings table differs.
    assert "actor_rollout_ref.actor.ppo_mini_batch_size=256" in command
    assert "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16" in command
    assert "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16" in command
    assert "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16" in command
    assert "actor_rollout_ref.rollout.tensor_model_parallel_size=1" in command
    assert "actor_rollout_ref.rollout.gpu_memory_utilization=0.5" in command
    assert "actor_rollout_ref.rollout.enforce_eager=false" in command
    assert "actor_rollout_ref.rollout.free_cache_engine=false" in command
    assert "actor_rollout_ref.rollout.reuse_weights_across_turns=true" in command
    assert "actor_rollout_ref.ref.fsdp_config.param_offload=true" in command
    # RLVMR's run_sciworld.sh values. The inherited 4096/512 measurably bound: at the
    # real max_steps=30 the probe logged response_length/max exactly 512.0 with
    # clip_ratio up to 0.003, i.e. truncated actions drawing the invalid-action
    # penalty. The prompt cap never bound (max 1207) but is matched too, so no length
    # in the RLVMR comparison needs a "different but harmless" argument.
    assert "data.max_prompt_length=6000" in command
    assert "data.max_response_length=1024" in command
    # One JVM per env worker, so the CPU reservation must not stay at the base 0.1.
    assert "env.resources_per_worker.num_cpus=0.2" in command
    assert "env.sciworld.simplifications_preset=easy" in command
    # 'unseen' = RLVMR's level 1, the jar's test variations. RLVMR's run_sciworld.sh
    # sets generalization_level=0; this is the one place we differ, and it is not a
    # training difference -- levels 0 and 1 share one train set, so the label only
    # picks which partition the in-training val pass reports (we report the harder
    # one, matching what our ALFWorld profile does). The reported numbers come from
    # the managed eval grid, which sweeps all three labels regardless.
    assert "env.sciworld.eval_dataset=unseen" in command
    # RLVMR's SciWorldEnvironmentManager never passes history_length to
    # build_text_obs, so it uses that method's default of 2. (OPID's fork of
    # run_sciworld.sh raises it to 5 -- that is OPID's change, not RLVMR's.)
    assert "env.history_length=2" in command
    # The RLVMR script does not set gamma, so it must stay at the config
    # default rather than inheriting ALFWorld's resolved 0.95.
    assert "algorithm.gamma=0.95" not in command


def test_sciworld_disables_invalid_action_penalty(monkeypatch):
    """ScienceWorld must end up at RLVMR's False, overriding the base override.

    This is a REWARD difference, not a throughput knob. RLVMR's run_alfworld.sh sets
    use_invalid_action_penalty=True while its run_sciworld.sh sets False -- the
    asymmetry is theirs. Our BASE_OVERRIDES carry the ALFWorld value, so the sciworld
    profile has to win, and it only wins if the profile list is emitted AFTER the base
    list (Hydra is last-wins). Asserting on the last occurrence is what makes this test
    catch an ordering regression rather than just a missing token.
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
    Since success is 'done and score > 0', lowering the JVM limit to max_steps
    would make the env fire 'done' on truncation and count every timed-out
    episode holding partial credit as a win -- silently inflating success_rate
    and breaking comparability with RLVMR's published numbers.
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


def test_webshop_train_does_not_use_run_formal_values(monkeypatch):
    """The profile must NOT regress to the legacy launcher's
    WebShop values (micro=8/logprob=16/TP1/vLLM=0.6)."""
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


def test_search_profile_matches_paper_runtime(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse(
        "train", "--dataset", "search", "--method", "global-2", "--student", "student",
        "--teacher", SEARCH_1P5B_TEACHER,
    )
    command, manifest = _build_command(args, 0)
    assert "data.train_files=" + str(GTL_ROOT / "data/searchR1_processed_direct/train.parquet") in command
    assert "data.val_files=" + str(GTL_ROOT / "data/searchR1_processed_direct/test_2048.parquet") in command
    assert "data.train_batch_size=128" in command
    assert "data.val_batch_size=512" in command
    assert "data.max_prompt_length=4096" in command
    assert "data.max_response_length=512" in command
    assert "env.env_name=search" in command
    assert "env.max_steps=4" in command
    assert "env.history_length=4" in command
    assert "actor_rollout_ref.actor.ppo_mini_batch_size=256" in command
    assert "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16" in command
    assert "actor_rollout_ref.rollout.gpu_memory_utilization=0.5" in command
    assert "actor_rollout_ref.actor.invalid_action_penalty_coef=0.01" in command
    assert "actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.1" in command
    assert "env.search.topk=3" in command
    assert "trainer.save_freq=150" in command
    assert "trainer.test_freq=15" in command
    assert "trainer.total_training_steps=150" in command
    assert "+algorithm.gtl.enable=true" in command
    resolved = manifest["resolved_config"]
    assert resolved["dataset_profile"]["val_file"] == "test_2048.parquet"
    assert resolved["cli"]["train_size"] == 128
    assert resolved["cli"]["val_size"] == 512


def test_search_grpo_matches_teacher_launcher_contract(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse("train", "--dataset", "search", "--method", "grpo", "--student", "student")
    command, manifest = _build_command(args, 0)
    assert "algorithm.compute_mean_std_cross_steps=false" in command
    assert "actor_rollout_ref.actor.use_kl_loss=true" in command
    assert "actor_rollout_ref.actor.kl_loss_type=low_var_kl" in command
    assert command.count("actor_rollout_ref.actor.kl_loss_coef=0.001") == 1
    assert command.index("actor_rollout_ref.actor.kl_loss_coef=0.001") > command.index(
        "actor_rollout_ref.actor.kl_loss_coef=0.01"
    )
    assert "trainer.total_training_steps=150" in command
    assert manifest["resolved_config"]["dataset_profile"]["total_training_steps"] == 150


def test_search_cli_overrides_still_win_paper_defaults(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse(
        "train", "--dataset", "search", "--method", "grpo", "--student", "student",
        "--save-freq", "2", "--test-freq", "1", "trainer.total_training_steps=2",
        "algorithm.compute_mean_std_cross_steps=true",
    )
    command, _ = _build_command(args, 0)
    assert "trainer.save_freq=2" in command
    assert "trainer.test_freq=1" in command
    assert command[-2:] == [
        "trainer.total_training_steps=2",
        "algorithm.compute_mean_std_cross_steps=true",
    ]
def test_search_url_env_and_user_override_use_one_resolver(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "key")
    monkeypatch.setenv("SEARCH_URL", "http://retriever.internal:9000/retrieve")
    args = parse(
        "train", "--dataset", "search", "--method", "grpo", "--student", "student",
        "env.search.search_url=http://explicit:7000/retrieve",
    )
    command, _ = _build_command(args, 0)
    assert command.count("env.search.search_url=http://explicit:7000/retrieve") == 2
    assert "env.search.search_url=http://retriever.internal:9000/retrieve" not in command
    assert command[-1] == "env.search.search_url=http://explicit:7000/retrieve"


def test_search_eval_grid_stays_single_cell_until_validated():
    grid = _eval_grid(parse(
        "eval", "--dataset", "search", "--method", "grpo", "--student", "s",
        "--checkpoint", "/tmp/gtl-fixtures/checkpoints/m",
    ), get_profile("search"))
    assert grid == [(0, 0, "default")]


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


def _seed_data_root(tmp_path):
    data_root = tmp_path / "data" / "verl-agent" / "text"
    data_root.mkdir(parents=True)
    (data_root / "train.parquet").write_text("")
    (data_root / "test.parquet").write_text("")
    return data_root


def test_preflight_passes_for_valid_eval(tmp_path, monkeypatch):
    monkeypatch.setattr("gtl_runner.cli.GTL_ROOT", tmp_path)
    _seed_data_root(tmp_path)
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


def test_require_asset_rejects_external_symlink(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    external = tmp_path / "external.parquet"
    external.write_text("data")
    link = root / "train.parquet"
    link.symlink_to(external)
    with pytest.raises(ValueError, match="resolves outside GTL_ROOT"):
        require_asset(link, root, "Search train data")


def test_require_asset_allows_explicit_external_symlink(tmp_path, capsys):
    root = tmp_path / "root"
    root.mkdir()
    external = tmp_path / "external.parquet"
    external.write_text("data")
    link = root / "train.parquet"
    link.symlink_to(external)
    require_asset(link, root, "Search train data", allow_external=True)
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
    external = tmp_path / "model"
    external.mkdir()
    args = parse(
        "train", "--dataset", "alfworld", "--method", "grpo", "--student", str(external),
        "--allow-external-assets",
    )
    _preflight(args, get_method("grpo"), get_profile("alfworld"))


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
    assert "hostname" in prov and "timestamp" in prov and "gtl_root" in prov


# ---------------------------------------------------------------------------
# Timestamped run identities: non-overwriting layout and lifecycle metadata
# ---------------------------------------------------------------------------


def test_default_run_id_is_timestamped_and_seeded():
    now = datetime(2026, 9, 8, 12, 34, 56, tzinfo=timezone.utc)
    run_id = _default_run_id("train", 3, now)
    assert run_id.startswith("train-20260908T123456Z-s3-")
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
    a.run_id = _default_run_id("train", 0, datetime(2026, 9, 8, 1, 0, 0, tzinfo=timezone.utc))
    b = parse("train", "--dataset", "alfworld", "--method", "grpo", "--student", "student")
    b.run_id = _default_run_id("train", 0, datetime(2026, 9, 8, 2, 0, 0, tzinfo=timezone.utc))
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
    status = _run_command(["true"], output_dir, os.environ.copy(), started_at="2026-09-08T00:00:00Z")
    assert status["status"] == "succeeded"
    assert status["started_at"] == "2026-09-08T00:00:00Z"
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
# Regression guard for a real defect: every gtl_* method hard-coded
# teacher_score=0.5 while the ALFWorld teacher's measured score is 0.70625 and
# the WebShop teacher's is 0.603125.  The value sets the zero point of BOTH the
# global gate q_t = max(1 - EMA(R_S)/p_T, 0) and the teacher_adv local term
# relu(p_T - pass_rate_g)/p_T, so under-setting it extinguishes both early and
# silently cuts the KD dose -- no crash, no warning, only a wrong run.
# ---------------------------------------------------------------------------

ALF_TEACHER = "/tmp/gtl-legacy/artifacts/teachers/q25_1p5b_grpo_step150"
WS_TEACHER = "/tmp/gtl-legacy/ckpt/webshop/hf_merged_step150/grpo"
WS3B_TEACHER = (
    "/tmp/gtl-legacy/ckpt/webshop/"
    "ws_q25_3b_grpo_teacher750_r1024_g8_ms15_s0_v1/hf/global_step_150"
)
# Both Search teachers are verl checkpoints, so both end in the same three
# generic segments and share the basename `huggingface`.
SEARCH_1P5B_TEACHER = (
    "checkpoints/search/grpo/qwen2.5-1.5b-instruct/teacher-none/"
    "formal-seed0-20260908b-1p5b-300/global_step_150/actor/huggingface"
)
SEARCH_3B_TEACHER = (
    "checkpoints/search/grpo/qwen2.5-3b-instruct/teacher-none/"
    "formal-seed0-20260908b-3b-300/global_step_150/actor/huggingface"
)

#: Every teacher a managed GTL run may resolve, with its measured p_T.
MEASURED_TEACHERS = [
    ("alfworld", ALF_TEACHER, 0.70625),
    ("alfworld", "/tmp/gtl-legacy/artifacts/teachers/q25_3b_grpo_step150", 0.74375),
    ("webshop", WS_TEACHER, 0.603125),
    ("webshop", WS3B_TEACHER, 0.5859375),
    ("search", SEARCH_1P5B_TEACHER, 0.14375),
    ("search", SEARCH_3B_TEACHER, 0.4607421875),
]

GTL_METHODS = sorted(
    method_id
    for method_id, method in METHODS.items()
    if any(o.startswith("+algorithm.gtl.enable=true") for o in method.overrides)
)


def _gtl_train_command(monkeypatch, dataset, method_id, teacher, *overrides):
    monkeypatch.setenv("WANDB_API_KEY", "key")
    args = parse("train", "--dataset", dataset, "--method", method_id,
                 "--student", "student", "--teacher", teacher, *overrides)
    _require_common(args)
    command, _ = _build_command(args, 0)
    return command


def test_no_method_hardcodes_teacher_score():
    """It depends on (dataset, teacher), so no single method constant can be right."""
    for method_id, method in METHODS.items():
        offenders = [o for o in method.overrides if "gtl.teacher_score" in o]
        assert not offenders, f"{method_id} hard-codes {offenders}"


@pytest.mark.parametrize("method_id", GTL_METHODS)
def test_gtl_methods_get_measured_alfworld_teacher_score(monkeypatch, method_id):
    command = _gtl_train_command(monkeypatch, "alfworld", method_id, ALF_TEACHER)
    assert "+algorithm.gtl.teacher_score=0.70625" in command


def test_gtl_teacher_score_is_dataset_specific(monkeypatch):
    """Same method, different dataset -> different measured teacher."""
    alf = _gtl_train_command(monkeypatch, "alfworld", "global-2", ALF_TEACHER)
    ws = _gtl_train_command(monkeypatch, "webshop", "global-2", WS_TEACHER)
    assert "+algorithm.gtl.teacher_score=0.70625" in alf
    assert "+algorithm.gtl.teacher_score=0.603125" in ws


def test_non_gtl_method_gets_no_teacher_score(monkeypatch):
    command = _gtl_train_command(monkeypatch, "alfworld", "grpo", ALF_TEACHER)
    assert not any("gtl.teacher_score" in value for value in command)


def test_unmeasured_teacher_is_a_loud_error(monkeypatch):
    """A wrong teacher_score does not crash at runtime, so it must fail here."""
    with pytest.raises(ValueError, match="no measured teacher_score"):
        _gtl_train_command(monkeypatch, "alfworld", "global-2",
                           "/tmp/gtl-legacy/artifacts/teachers/q25_7b_grpo_step150")


@pytest.mark.parametrize("prefix", ["+", "++"])
def test_explicit_user_override_wins_and_skips_the_registry(monkeypatch, prefix):
    """An explicit override must not require a registry entry it will not use."""
    command = _gtl_train_command(
        monkeypatch, "alfworld", "global-2",
        "/tmp/gtl-legacy/artifacts/teachers/q25_7b_grpo_step150",
        f"{prefix}algorithm.gtl.teacher_score=0.9",
    )
    supplied = [v for v in command if "gtl.teacher_score" in v]
    assert supplied == [f"{prefix}algorithm.gtl.teacher_score=0.9"]


# ---------------------------------------------------------------------------
# The registry is keyed on path SEGMENTS, not the basename
#
# verl writes every checkpoint to `<run>/global_step_<n>/actor/huggingface`, so
# a basename-keyed registry cannot tell two teachers of the same dataset apart:
# both Search teachers are `.../huggingface`, and the WebShop 3B teacher is
# `.../global_step_150`.  Matching segments fixes that but makes a generic key
# dangerous in the other direction, hence the specificity guard.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dataset,teacher,expected", MEASURED_TEACHERS)
def test_every_managed_teacher_resolves(dataset, teacher, expected):
    score = teacher_scores.lookup(dataset, teacher)
    assert score is not None, f"{dataset} {teacher} is unregistered"
    assert score.value == expected


def test_search_teachers_share_a_basename_but_not_a_score():
    """The collision this registry's segment matching exists to survive."""
    assert SEARCH_1P5B_TEACHER.rsplit("/", 1)[-1] == SEARCH_3B_TEACHER.rsplit("/", 1)[-1]
    small = teacher_scores.lookup("search", SEARCH_1P5B_TEACHER)
    large = teacher_scores.lookup("search", SEARCH_3B_TEACHER)
    assert small.value != large.value


def test_no_registry_key_is_a_generic_checkpoint_segment():
    """A key like `grpo` would claim every checkpoint filed under one."""
    for dataset, key in teacher_scores.TEACHER_SCORES:
        anchor = key.split("/")[0]
        assert anchor not in teacher_scores.GENERIC_SEGMENTS, f"({dataset}, {key})"


def test_an_unrelated_checkpoint_under_a_generic_segment_stays_unmeasured():
    """Regression: a bare `grpo` key handed this path the 1.5B's score."""
    assert teacher_scores.lookup(
        "webshop",
        "checkpoints/webshop/grpo/qwen2.5-7b-instruct/teacher-none/"
        "some-future-run/global_step_150/actor/huggingface",
    ) is None


def test_webshop_3b_teacher_no_longer_needs_a_hand_written_override(monkeypatch):
    command = _gtl_train_command(monkeypatch, "webshop", "global-2", WS3B_TEACHER)
    assert "+algorithm.gtl.teacher_score=0.5859375" in command


def test_search_teachers_no_longer_need_a_hand_written_override(monkeypatch):
    small = _gtl_train_command(monkeypatch, "search", "global-2", SEARCH_1P5B_TEACHER)
    large = _gtl_train_command(monkeypatch, "search", "global-2", SEARCH_3B_TEACHER)
    assert "+algorithm.gtl.teacher_score=0.14375" in small
    # NOT 0.4285: that is the critic/score/mean caliber the 2026-09-09 Search
    # GTL runs passed by hand.  The gate consumes episode/success_rate.
    assert "+algorithm.gtl.teacher_score=0.4607421875" in large

