"""Canonical method identities for the lightweight GTL runner.

Each :class:`Method` declares its mathematical identity explicitly:

* ``overrides`` are the method-specific Hydra overrides (advantage schedule,
  co-efficients, GTL schedule, skills, ...).
* ``kl_overrides`` are the method-specific Kullback-Leibler configuration.  KL
  handling is part of the method identity, so it is declared here rather than
  silently hard-coded by the CLI.  The CLI never overrides ``use_kl_loss`` or
  ``kl_loss_*`` on its own; only a method profile (or an explicit user Hydra
  override) may set them.

Identity rules:

* ``grpo`` uses an actor KL penalty to the frozen reference policy
  (``use_kl_loss=true``, ``kl_loss_type=low_var_kl``, ``kl_loss_coef=0.01``),
  matching the legacy 8-GPU formal run.  Removing it would silently change the
  method to "GRPO without KL".
* ``grpo_zvar`` is ``grpo`` plus one numerical-hygiene switch:
  ``algorithm.zero_variance_advantage=true``.  A zero-variance group (reward
  std < 1e-4) yields advantage 0 rather than ``-penalty/epsilon`` = O(1e5).  It
  is recorded as a *distinct* method — not a silent patch of ``grpo`` — so the
  paper can state exactly which runs used the stabilized variant.  The
  divide-by-std GRPO formula and the KL identity are unchanged; this is NOT
  Dr.GRPO (which drops the divide-by-std entirely).
* ``sod_grpo_opd`` / ``atod_anneal`` / ``atod_full`` / ``global-2`` put their
  divergence-to-teacher in the *advantage* (OPD/ATOD) or in a dedicated
  reverse-KL loss (``global-2``), never as an actor KL-to-reference penalty.
  They therefore set ``use_kl_loss=false`` explicitly so the CLI cannot
  silently reintroduce one.

The ``sod_*`` prefix is intentional: the legacy project used ``pure_opd`` and
``grpo_opd`` for a different, loss-space KD implementation.  Reusing those IDs
for this advantage-space implementation would make unlike algorithms appear
comparable.

``algorithm.use_kl_in_reward`` is shared (``false`` for every method) and
remains a CLI base override, not a method-specific one.

``algorithm.gtl.teacher_score`` is likewise NOT declared here.  It is the
teacher's measured success rate, so it depends on (dataset, teacher checkpoint)
and not on the method; hard-coding one constant per method silently mis-set it
for every dataset but one.  The CLI looks it up in
:mod:`gtl_runner.teacher_scores` and appends it for any method that enables
GTL.  A method registry that wants a different value must state it as an
explicit ``++algorithm.gtl.teacher_score=`` override with a written reason.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Method:
    trainer_module: str
    needs_teacher: bool
    trainable: bool = True
    overrides: tuple[str, ...] = ()
    # Explicit method-specific KL configuration.  Never empty for a trainable
    # method so the KL identity is visible, not implicit.
    kl_overrides: tuple[str, ...] = ()


# GRPO: actor KL penalty to the frozen reference policy (legacy identity).
GRPO_KL: tuple[str, ...] = (
    "actor_rollout_ref.actor.use_kl_loss=true",
    "actor_rollout_ref.actor.kl_loss_type=low_var_kl",
    "actor_rollout_ref.actor.kl_loss_coef=0.01",
)

# OPD/GTL methods: the divergence-to-teacher lives in the advantage (OPD) or a
# dedicated reverse-KL loss (GTL), not as an actor KL-to-reference penalty.  Set
# explicitly so the CLI cannot silently flip it.
NO_ACTOR_KL: tuple[str, ...] = ("actor_rollout_ref.actor.use_kl_loss=false",)


METHODS = {
    "prompt_only": Method(
        "verl.trainer.main_ppo", needs_teacher=False, trainable=False,
        kl_overrides=NO_ACTOR_KL,
    ),
    "grpo": Method(
        "verl.trainer.main_ppo", needs_teacher=False, kl_overrides=GRPO_KL,
    ),
    # grpo_zvar: GRPO with zero-variance advantage zeroing.  The ONLY math
    # difference from ``grpo`` is that a group whose reward std collapses below
    # 1e-4 gets advantage 0 (no learnable signal) instead of ``-penalty/epsilon``
    # exploding to O(1e5).  The divide-by-std formula and KL identity are
    # identical to ``grpo``.  This is the managed GRPO baseline for ALFWorld and
    # WebShop -- including the teacher runs -- while ``grpo`` stays
    # byte-identical for ScienceWorld and the historical baselines.
    "grpo_zvar": Method(
        "verl.trainer.main_ppo", needs_teacher=False, kl_overrides=GRPO_KL,
        overrides=("algorithm.zero_variance_advantage=true",),
    ),
    "sod_grpo_opd": Method(
        "verl.trainer.main_sod",
        needs_teacher=True,
        overrides=(
            "+algorithm.sod.use_external_teacher=true",
            "+algorithm.sod.mode=uniform",
            "+algorithm.sod.opd_only=false",
            "+algorithm.sod.opd_coef=1.0",
        ),
        kl_overrides=NO_ACTOR_KL,
    ),
    "atod_anneal": Method(
        "verl.trainer.main_atod",
        needs_teacher=True,
        overrides=(
            "+algorithm.sod.use_external_teacher=true",
            "+algorithm.atod.kl_coef=1.0",
            "+algorithm.atod.rl_coef=1.0",
            "+algorithm.atod.enable_coef_anneal=true",
            "+algorithm.atod.coef_anneal_steps=80",
            "+algorithm.atod.kl_coef_min=0.1",
            "+algorithm.atod.rl_coef_max=2.0",
            "+algorithm.atod.enable_tip=false",
            "+algorithm.atod.tip_mean_preserve=false",
            "+algorithm.atod.enable_soft_curriculum=false",
        ),
        kl_overrides=NO_ACTOR_KL,
    ),
    "atod_full": Method(
        "verl.trainer.main_atod",
        needs_teacher=True,
        overrides=(
            "+algorithm.sod.use_external_teacher=true",
            "+algorithm.atod.kl_coef=1.0",
            "+algorithm.atod.rl_coef=1.0",
            "+algorithm.atod.enable_coef_anneal=true",
            "+algorithm.atod.coef_anneal_steps=80",
            "+algorithm.atod.kl_coef_min=0.1",
            "+algorithm.atod.rl_coef_max=2.0",
            "+algorithm.atod.enable_tip=true",
            "+algorithm.atod.tip_rho=1.0",
            "+algorithm.atod.tip_min_turns=3",
            "+algorithm.atod.tip_mean_preserve=false",
            "+algorithm.atod.enable_soft_curriculum=false",
        ),
        kl_overrides=NO_ACTOR_KL,
    ),
    # ---- MAIN METHOD ------------------------------------------------------
    # ``global-2``: outcome-gap annealed OPD with an irreversible handoff.
    #
    #   p_T   = mean episode/success_rate over the teacher run's LAST FIVE training
    #           steps (gtl_runner/teacher_scores.py) -- fixed, no extra eval.
    #   p_S,t = (1/5) sum_{i=t-5}^{t-1} R_{S,i}, the trailing uniform mean over the
    #           student's own training success rate.  observe() runs after the
    #           update, so step t's own outcome can never set step t's own weight.
    #   q_t   = max(1 - p_S,t / p_T, 0),   lambda_t = lambda_max * q_t
    #   handoff: the first time p_S,t >= p_T (window full), lambda is pinned to 0
    #           FOREVER and the teacher forward is skipped outright.
    #
    # NO local/per-group term: keep_pass_rate=false and shape_c=0 make the M3 shape
    # an exact no-op, so row_w == q_t uniformly.  This is deliberate -- the ALFWorld
    # component ablation put global_only at 0.781 vs local-only at 0.453, and the
    # the local term regressed the 7B student (see the paper).  One gate, one
    # hyperparameter surface (lambda_max), one measured constant (p_T).
    #
    # The controller is a trailing-5 uniform mean plus the latch: an irreversible
    # decision needs a low-variance trigger.  The ablation variants (alternative
    # controllers, shape terms, no-handoff) are not part of this release.
    "global-2": Method(
        "verl.trainer.main_sod",
        needs_teacher=True,
        overrides=(
            "+algorithm.sod.use_external_teacher=true",
            "+algorithm.sod.mode=uniform",
            "+algorithm.sod.opd_only=false",
            "+algorithm.gtl.enable=true",
            "+algorithm.gtl.lambda_max=1.0",
            # Trailing-5 window replaces the EMA; ema_beta is inert when window>0
            # but is still validated/persisted, so keep it at the registered value.
            "+algorithm.gtl.ema_beta=0.5",
            "+algorithm.gtl.window=5",
            "+algorithm.gtl.handoff=true",
            "+algorithm.gtl.handoff_patience=1",
            # No local term: row_w == q_t.
            "+algorithm.gtl.use_shape=true",
            "+algorithm.gtl.shape_mode=progress",
            "+algorithm.gtl.shape_c=0.0",
            "+algorithm.gtl.shape_normalize=false",
            "+algorithm.gtl.keep_pass_rate=false",
        ),
        kl_overrides=NO_ACTOR_KL,
    ),
}


def get_method(method_id: str) -> Method:
    try:
        return METHODS[method_id]
    except KeyError as exc:
        names = ", ".join(METHODS)
        raise ValueError(f"unknown method {method_id!r}; choose one of: {names}") from exc
