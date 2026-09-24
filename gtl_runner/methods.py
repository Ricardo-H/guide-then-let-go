"""Canonical method identities for the GTL runner.

Each :class:`Method` declares its mathematical identity explicitly: ``overrides``
are the method-specific Hydra overrides (advantage schedule, coefficients, GTL
schedule) and ``kl_overrides`` the KL configuration.  KL handling is part
of the method identity, so it is declared here rather than hard-coded by the CLI:
the CLI never sets ``use_kl_loss`` or ``kl_loss_*`` on its own.

``grpo`` keeps the actor KL penalty to the frozen reference policy; the
teacher-based methods set ``use_kl_loss=false`` explicitly, because their
divergence-to-teacher lives in the advantage as ``A_OPD = log p_T - log p_S``
(teacher log-probs detached), never as a KL-to-reference penalty.

The four teacher-based methods are distinct algorithms, not four settings of
one -- they differ in *how the teacher weight multiplying A_OPD is set*:
``grpo_opd`` holds it fixed, ``sod`` adapts it per turn to measured
student/teacher disagreement, ``atod`` anneals it on a fixed step schedule, and
``gats`` (Gap-Adaptive Teacher Scheduling) sets it from the measured capability
gap between student and teacher.

``algorithm.use_kl_in_reward`` is shared (``false`` everywhere) and stays a CLI
base override.  ``algorithm.gtl.teacher_score`` is likewise NOT declared here: it
is the teacher's measured success rate, so it depends on the teacher checkpoint
and not on the method.  It is supplied per run with ``--teacher-score``, and a
method that reads it refuses to build a command without one.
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
    # grpo: the no-teacher baseline, and the method teachers are trained with.
    # The actor KL penalty to the frozen reference is its identity (GRPO_KL);
    # plainly GRPO, not Dr.GRPO.
    #
    # No ``zero_variance_advantage``: that switch zeroes the advantage of any
    # group whose reward std < 1e-4.  ``BASE_OVERRIDES`` sets
    # ``compute_mean_std_cross_steps=true``, which makes every normalized row part
    # of its own group's statistics, so the guard has nothing left to guard and
    # keeping it would only make this method differ from plain GRPO on degenerate
    # groups.
    "grpo": Method(
        "verl.trainer.main_ppo", needs_teacher=False, kl_overrides=GRPO_KL,
    ),
    # ---- BASELINES --------------------------------------------------------
    # grpo_opd: fixed-weight advantage-space GRPO + OPD.  The teacher term
    # enters the advantage at a constant coefficient (opd_coef=1.0) for the
    # entire run -- no schedule, no gate.  Named ``grpo_opd`` rather than
    # ``sod_grpo_opd``: it is the uniform (non-adaptive) counterpart to ``sod``,
    # not a SOD variant.
    "grpo_opd": Method(
        "verl.trainer.main_sod",
        needs_teacher=True,
        overrides=(
            "+algorithm.sod.mode=uniform",
            "+algorithm.sod.opd_only=false",
            "+algorithm.sod.opd_coef=1.0",
        ),
        kl_overrides=NO_ACTOR_KL,
    ),
    # sod: the inherited adaptive step-wise baseline (ATOD lineage).  Same
    # advantage-space term as grpo_opd, but per-turn weights adapt to measured
    # student/teacher disagreement.
    "sod": Method(
        "verl.trainer.main_sod",
        needs_teacher=True,
        overrides=(
            "+algorithm.sod.mode=stepwise",
            "+algorithm.sod.opd_only=false",
            "+algorithm.sod.opd_coef=1.0",
            "+algorithm.sod.epsilon=1e-6",
            "+algorithm.sod.delta=0.2",
        ),
        kl_overrides=NO_ACTOR_KL,
    ),
    # atod: coefficient annealing with T-DUR/TIP.  The teacher weight anneals on
    # a FIXED TIME schedule -- kl_coef 1.0 -> 0.1, rl_coef 1.0 -> 2.0 over
    # ``coef_anneal_steps=80`` -- regardless of how the student is doing.  That
    # independence is what ``gats`` replaces with a measured capability gap, so
    # this is the contrast case, not a tuning variant.  ``enable_soft_curriculum``
    # and ``tip_mean_preserve`` stay false to preserve the legacy contract.
    "atod": Method(
        "verl.trainer.main_atod",
        needs_teacher=True,
        overrides=(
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
    # gats (Gap-Adaptive Teacher Scheduling): the OPD weight is governed by the
    # measured teacher-student capability gap, with an irreversible handoff --
    # that is the whole contrast with ``atod``, which anneals on step count
    # regardless of how the student is doing.
    #
    #   p_T   = teacher reference score M_T: mean episode/success_rate over the
    #           teacher run's LAST FIVE training steps, measured once and passed
    #           as --teacher-score -- no extra eval.
    #   p_S,t = M_{S,t}: trailing uniform mean over the student's own training
    #           success rate.  observe() runs after the update, so step t's own
    #           outcome can never set step t's own weight.
    #   q_t   = max(1 - p_S,t / p_T, 0),   lambda_t = lambda_max * q_t
    #   handoff: the first time p_S,t >= p_T (window full), lambda is pinned to 0
    #           FOREVER and the teacher forward is skipped outright.
    #
    # The teacher term itself is A_OPD = log p_T - log p_S (teacher log-probs
    # detached), folded into the GRPO advantage at weight lambda_t -- the same
    # advantage-space form as ``grpo_opd``/``sod``/``atod``, so the methods
    # differ only in how the weight is chosen (fixed / per-turn / step-annealed
    # / measured capability gap).
    #
    # No local/per-group term: keep_pass_rate=false and shape_c=0 make the shape
    # term an exact no-op, so row_w == q_t uniformly.  One gate, one
    # hyperparameter (lambda_max), one measured constant (p_T).
    "gats": Method(
        "verl.trainer.main_sod",
        needs_teacher=True,
        overrides=(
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
