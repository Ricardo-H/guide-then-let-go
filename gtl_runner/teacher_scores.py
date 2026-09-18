"""Measured teacher scores, keyed by (dataset, teacher path segments).

``algorithm.gtl.teacher_score`` is NOT a free hyperparameter.  It is the
teacher's MEASURED mean success rate, and it enters the method in two places:

1. the global gate ``q_t = max(1 - EMA(R_S) / p_T, 0)`` (:class:`GTLSchedule`),
   whose zero point is "the student has caught up with the teacher";
2. the ``teacher_adv`` local term ``relu(p_T - pass_rate_g) / p_T``, whose zero
   point is "the student has caught up with the teacher ON THIS GROUP".

Setting it below the true value therefore extinguishes BOTH terms early and
silently cuts the KD dose.  Setting it above the true value keeps distilling
from a teacher the student has already passed.  It is a measurement, so it is
recorded here with its provenance rather than hard-coded per method.

The value is dataset-specific because a "teacher checkpoint" is trained per
environment: ``q25_1p5b_grpo_step150`` names an ALFWorld-trained 1.5B for
ALFWorld and a *different* WebShop-trained 1.5B for WebShop.

Canonical definition (G56 M4 protocol, ``G56_M4_P0_DIAGNOSTICS_PROTOCOL_0908.md``):
the mean ``episode/success_rate`` over the teacher source run's LAST FIVE
consecutive training steps (146-150), under the same training protocol as the
student.  ``episode/success_rate`` specifically, because that is the metric
:meth:`GTLSchedule.observe` consumes on the student side
(``sod_ray_trainer.py``), and a gate that compares two different metrics has no
defined zero point.  This is deliberately NOT an OOD eval-panel number -- G54's
7B ``74.61%`` is a different model on a frozen occurrence panel and must never
be substituted here (see
``G56_ALF_TEACHER_SCORE_PROVENANCE_ADJUDICATION_0908.md``).

Values are recorded as EXACT COUNTS rather than the mean of the three-decimal
values a ``run.log`` keeps.  ALFWorld's runtime value is ``0.70625``: launch
argv, ``g49_qdagger_state`` and the exact-count prereg all agree, and the
150-step controller trace replays against it with zero error.  The v1 binding
file recomputes ``0.7062`` only because its source log kept three decimals; the
binding is not a verbatim binding of the runtime value.  We keep the
three-way-confirmed ``0.70625``, and every entry added since follows that
precedent.

Search-QA caliber warning
-------------------------
The Search-QA teacher scores quoted in earlier internal notes (1.5B
``14.35``, 3B ``42.85``) are ``critic/score/mean`` -- the mean EM *reward*,
which carries the format penalty -- not ``episode/success_rate``.  On the 1.5B
teacher the two calibers agree to three decimals; on the 3B teacher they differ
by 3.2 points (``critic/score/mean`` 0.428479 vs ``episode/success_rate``
0.4607421875).  This module registers the ``episode/success_rate`` caliber for
both, so the gate compares like with like.  Note that the 2026-09-09 Search GTL
runs passed ``0.4285`` as an explicit override: they ran against the *reward*
caliber and must be compared among themselves, not against runs that resolve
their p_T from this registry.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TeacherScore:
    value: float
    #: How the number was produced, so a reader never has to guess.
    provenance: str


#: Path segments that name a checkpoint's *format* or *step*, not the teacher.
#: A registry key made of these would silently claim every unrelated checkpoint
#: that happens to sit under one -- e.g. a bare ``grpo`` key matches every
#: ``checkpoints/<dataset>/grpo/.../global_step_150`` teacher, handing them the
#: 1.5B's score.  :func:`lookup` matches path segments, so keys must be
#: teacher-specific; :func:`_assert_specific_keys` enforces it.
GENERIC_SEGMENTS = frozenset(
    {
        "actor",
        "critic",
        "grpo",
        "hf",
        "hf_merged",
        "huggingface",
        "models",
        "ref",
        "teacher",
        "teachers",
    }
)


#: (dataset, teacher path-segment sequence) -> measured score.
#:
#: The key is matched against the ``--teacher`` path's segments, deepest first
#: (see :func:`lookup`), because the same teacher is referenced through several
#: absolute paths across the repo.  A key may be a single segment (a run
#: directory) or a ``a/b`` suffix -- whatever is the shallowest thing that
#: identifies exactly this teacher.  It may not be a generic segment: verl
#: writes every checkpoint to ``<run>/global_step_<n>/actor/huggingface``, so
#: two different teachers routinely share a basename.
TEACHER_SCORES: dict[tuple[str, str], TeacherScore] = {
    ("alfworld", "q25_1p5b_grpo_step150"): TeacherScore(
        0.70625,
        "mean episode/success_rate over teacher steps 146-150 "
        "(.844/.648/.672/.758/.609 = 108/83/86/97/78 of 128 = 452/640); "
        "three-way confirmed by launch argv, g49_qdagger_state.json and the "
        "zero-error 150-step controller replay.",
    ),
    ("alfworld", "q25_3b_grpo_step150"): TeacherScore(
        0.74375,
        "mean episode/success_rate over teacher steps 146-150 of the source run "
        "g31/c_grpo (artifacts/g31/logs/c_grpo.log in the legacy tree): "
        "109/88/74/106/99 of 128 = 476/640. The step-150 exact value .7734375 is "
        "confirmed by that run's wandb-summary.json. Note the 2026-09-06 7B run "
        "passed 0.7438 as an explicit override -- that is the mean of the "
        "three-decimal log values (.852/.688/.578/.828/.773), the same truncation "
        "the G56 adjudication flagged for the 1.5B teacher (.7062 vs .70625). "
        "We keep the exact-count 0.74375, matching the 1.5B precedent. No binding "
        "JSON or g49_qdagger_state exists for this teacher.",
    ),
    ("webshop", "hf_merged_step150/grpo"): TeacherScore(
        0.603125,
        "WebShop 1.5B teacher. Mean episode/success_rate over teacher steps "
        "146-150 (.640625/.6171875/.578125/.71875/.4609375 = 82/79/74/92/59 of "
        "128 = 386/640); binding ws_q25_1p5b_grpo_step150_teacher_score.v1.json, "
        "runtime_value matches g49_qdagger_state.json for both ws3b and ws7b. "
        "Source run ws_q25_t7b_grpo_ton_r1024_g8_ms15_s0; the registered key is "
        "the merged-HF copy this teacher is actually loaded from "
        "(<legacy-ckpt-root>/webshop/hf_merged_step150/grpo), keyed on two "
        "segments because the basename alone ('grpo') is generic.",
    ),
    ("webshop", "ws_q25_3b_grpo_teacher750_r1024_g8_ms15_s0_v1"): TeacherScore(
        0.5859375,
        "WebShop 3B teacher, loaded from <run>/hf/global_step_150. Mean "
        "episode/success_rate over teacher steps 146-150 = 80/70/69/82/74 of 128 "
        "= 375/640 (.625/.546875/.5390625/.640625/.578125), counted per "
        "trajectory (score > 0) from the source run's own rollout dumps "
        "<legacy-ckpt-root>/webshop/"
        "ws_q25_3b_grpo_teacher750_r1024_g8_ms15_s0_v1/{146..150}.jsonl. Matches "
        "the 0.5859 explicit override used by the 2026-09-11 ws7b runs and the "
        "paper teacher table. No run.log survives on this node, and no binding "
        "JSON or g49_qdagger_state exists for this teacher.",
    ),
    ("search", "formal-seed0-20260908b-1p5b-300"): TeacherScore(
        0.14375,
        "Search-QA 1.5B teacher (global_step_150 of a 300-step run). Mean "
        "episode/success_rate over steps 146-150 = 122/155/155/130/174 of 1024 "
        "= 736/5120; exact float64 values read from the offline W&B transaction "
        "log wandb/wandb/offline-run-20260908_234828-tq6geql2/run-tq6geql2.wandb "
        "(the run.log keeps only three decimals). The paper's 14.35 is the "
        "critic/score/mean caliber for the same steps (0.143512); the two agree "
        "to three decimals on this teacher. See the module docstring's caliber "
        "warning. This teacher has a tool-call collapse (~0 tool calls at eval, "
        "answers from parametric memory), inherited by any variant that "
        "distills from it with non-negligible weight.",
    ),
    ("search", "formal-seed0-20260908b-3b-300"): TeacherScore(
        0.4607421875,
        "Search-QA 3B teacher (global_step_150 of a 300-step run). Mean "
        "episode/success_rate over steps 146-150 = 464/477/499/424/495 of 1024 "
        "= 2359/5120; exact float64 values read from the offline W&B transaction "
        "log wandb/wandb/offline-run-20260908_234839-o7zkom0f/run-o7zkom0f.wandb. "
        "This DIFFERS from the 0.4285 the 2026-09-09 Search GTL runs passed as an "
        "explicit override by 3.2 points: 0.4285 is critic/score/mean (the EM "
        "reward, which carries the format penalty), not episode/success_rate. The "
        "gate consumes episode/success_rate on the student side, so that is the "
        "caliber registered here; runs that used 0.4285 are comparable among "
        "themselves only. See the module docstring's caliber warning.",
    ),
    ("sciworld", "sciworld-teacher-1p5b-grpo-s0-v4"): TeacherScore(
        0.20625,
        "ScienceWorld 1.5B teacher (150-step GRPO, penalty-off RLVMR caliber). "
        "Mean episode/success_rate over teacher steps 146-150 = 37/22/30/20/23 of "
        "128 = 132/640. Steps 146-148 read as exact float64 from the offline W&B "
        "transaction log wandb/wandb/offline-run-20260916_214908-8dzd2nxm/"
        "run-8dzd2nxm.wandb (0.2890625/0.171875/0.234375); that run's last two "
        "history records are truncated in the offline file, so 149-150 come from "
        "the run.log three-decimal values .156/.180, which invert UNIQUELY to "
        "20/128 and 23/128 (the neighbouring counts give .148/.164 and "
        ".172/.188). Confirmed by the 2026-09-17 sod_grpo_opd 14B run, whose "
        "RUN_ARGV.txt carries the same 0.20625. This teacher post-dates the "
        "reward-definition fix, so its success_rate is real completion "
        "(strict_success_rate == success_rate, simulator_truncated == 0); the "
        "superseded v1 teacher hit .977 at step 150 purely by the `wait` "
        "truncation exploit and must never be used as a p_T source. "
        "The registered key is the run directory, because the merged-HF copy the "
        "teacher is loaded from ends in the generic segment global_step_150 "
        "(<teacher-eval-root>/sciworld-teacher-1p5b-grpo-s0-v4/"
        "global_step_150). "
        "Measured against OUR variation-index ordering (variations_idx/L*_idx.json, "
        "derived from the jar), which is set-equal but NOT order-equal to RLVMR's "
        "checked-in copy; sampling reads that list by position, so regenerating the "
        "index into their order would silently shift every training draw and "
        "invalidate this number. That is why the RLVMR-caliber eval reads their "
        "ordering on the VAL side only.",
    ),
}


def _assert_specific_keys() -> None:
    """A generic key would silently mis-score an unrelated checkpoint.

    Only the key's SHALLOWEST segment has to be teacher-specific: that is where
    a match is anchored, so ``hf_merged_step150/grpo`` is fine even though
    ``grpo`` alone would not be.
    """
    offenders = sorted(
        f"({dataset}, {key})"
        for dataset, key in TEACHER_SCORES
        if key.split("/")[0] in GENERIC_SEGMENTS
    )
    if offenders:
        raise ValueError(
            "teacher registry keys must identify one teacher, but these are "
            f"generic checkpoint segments: {', '.join(offenders)}"
        )


_assert_specific_keys()


def lookup(dataset: str, teacher_path: str | None) -> TeacherScore | None:
    """Return the measured score for this teacher, or ``None`` if unmeasured.

    Matching walks the teacher path's segments from the DEEPEST outwards and
    returns the first registered key whose segment sequence ends there, longest
    key first.  Deepest-first means a checkpoint-specific key beats an
    enclosing run directory; matching on segments rather than the basename alone
    is required because verl writes every checkpoint to
    ``<run>/global_step_<n>/actor/huggingface``, so two teachers in the same
    dataset routinely share a basename (the two Search-QA teachers both end in
    ``huggingface``).
    """
    if not teacher_path:
        return None
    parts = [part for part in str(teacher_path).split("/") if part]
    keys = sorted(
        (key for candidate_dataset, key in TEACHER_SCORES if candidate_dataset == dataset),
        key=lambda key: -key.count("/"),
    )
    for end in range(len(parts), 0, -1):
        for key in keys:
            key_parts = key.split("/")
            start = end - len(key_parts)
            if start >= 0 and parts[start:end] == key_parts:
                return TEACHER_SCORES[(dataset, key)]
    return None


def describe() -> str:
    lines = ["dataset\tteacher\tteacher_score\tprovenance"]
    for (dataset, teacher), score in sorted(TEACHER_SCORES.items()):
        lines.append(f"{dataset}\t{teacher}\t{score.value}\t{score.provenance}")
    return "\n".join(lines)
