# Method Provenance

Where each method comes from: the canonical ID, the trainer module that
implements it, whether it needs an external teacher, and its upstream origin.
`gtl_runner/methods.py` is the authoritative registry; this file explains it in
terms of the project lineage.

## Lineage

Three upstream Apache-2.0 projects:

- **veRL** (Bytedance) — trainer/worker/Hydra infrastructure and GRPO.
- **SDAR** (ZJU-REAL) — on-policy distillation (OPD) trainers.
- **verl-agent / GiGPO** (NTU) — multi-turn agent rollout and the GiGPO core.

This project contributes the outcome-gap annealed distillation trainer with its
irreversible handoff, and the managed runtime. `../Notice.txt` has the full
license inventory.

## Registry

| Method ID | Trainer module | External teacher | Trainable | Origin |
|---|---|:--:|:--:|---|
| `prompt_only` | `verl.trainer.main_ppo` | no | no (eval only) | veRL inference/eval path |
| `grpo` | `verl.trainer.main_ppo` | no | yes | GRPO (veRL) |
| `grpo_opd` | `verl.trainer.main_sod` | yes | yes | Fixed-weight advantage-space GRPO+OPD |
| `sod` | `verl.trainer.main_sod` | yes | yes | Adaptive step-wise OPD (SDAR/ATOD lineage) |
| `atod` | `verl.trainer.main_atod` | yes | yes | ATOD fixed-time coefficient annealing + T-DUR |
| `global-2` | `verl.trainer.main_sod` | yes | yes | This paper: outcome-gap annealed OPD with irreversible handoff |

`prompt_only` loads a checkpoint and runs inference without training. Every
method except `grpo` requires `--teacher`.

## `grpo`

veRL's `main_ppo` GRPO path, used as the no-teacher baseline and to train the
teachers. Plain GRPO: the actor KL penalty to the frozen reference is its
identity, and it carries no numerical guard.

GRPO computes `adv = (score − group_mean) / (group_std + 1e-6)`. The failure
mode that used to motivate a guard is that a group whose reward std collapses to
~0 turns any per-token penalty (the −0.1 invalid-action penalty) into
`−0.1 / 1e-6 = −100000`. The guard patched that symptom by setting the advantage
to **0** for any group whose std < 1e-4.

`BASE_OVERRIDES` now removes the cause instead, by setting
`algorithm.compute_mean_std_cross_steps=true`. With cross-steps `false` the group
mean/std are computed over the de-duplicated population (the first turn of each
trajectory) while the normalization is applied to all flattened turns, so a
later-turn row outside the statistics population divides by a std of ~0 — and the
invalid-action penalty is billed per row, giving `(−0.1 − 0) / 1e-6 = −1e5`, after
which `grad_clip=1.0` compresses the real policy gradient by orders of magnitude.
With cross-steps `true` every normalized row is part of its group's statistics, so
no such row exists and the blowup cannot occur. The guard therefore has nothing
left to guard and is not applied; keep `grpo` plain.

Measured on qwen2.5-1.5b-instruct / ALFWorld / seed 1, same model and seed, the
guard's effect on the degenerate case was:

| | unguarded | guarded |
|---|---|---|
| `critic/advantages/min` | −100000 (10/10 steps) | −2.475 (0 blowups) |
| `actor/grad_norm` | 772 – 20610 | 0.61 – 1.57 |
| `timing_s/step` | ~250 s | ~133 s |

With cross-steps enabled those two columns are expected to coincide, since the
guard only ever fired on groups whose std < 1e-4 — a population cross-steps makes
structurally empty.

The three-flag caliber was measured end-to-end on WebShop 1.5B (5 environment
seeds, 1 rollout seed): `cross_steps=true` + `multi_turn.enable=false` +
`reuse_weights_across_turns=false` scores 0.619 eval success on a single GPU,
against 0.495 for the `cross_steps=true` + `multi_turn.enable=true` +
`reuse=true` variant at the same seed, and 0.644 for the original 8-GPU
reference caliber. These three are one protocol unit — see
`BASE_OVERRIDES` and the per-dataset `train_overrides`, and
`tests/trainer/test_gtl_runner.py::test_managed_protocol_pins_the_three_caliber_flags`.

ScienceWorld sets `use_invalid_action_penalty=false`, so the trigger condition
cannot occur there at all — the numbers stay comparable to RLVMR Table 1.

## `grpo_opd` — fixed-weight advantage-space GRPO + OPD

`main_sod` with `opd_only=false`, `mode=uniform`, `opd_coef=1.0`. The teacher
contributes a constant-coefficient token-level advantage term for the whole run:
no schedule, no gate. This is the "pure OPD" row in the paper's main tables.

Registered as `grpo_opd`, not `sod_grpo_opd` — the `sod_` prefix invited reading
it as a SOD variant when it is the *uniform* counterpart to `sod`. The legacy
project used `pure_opd` for a loss-space KD objective; that ID stays
unregistered so unlike algorithms cannot share a name.

## `sod` — adaptive step-wise OPD

`main_sod` with `mode=stepwise`, `epsilon=1e-6`, `delta=0.2`, `skill_all=false`.
Same advantage-space term as `grpo_opd`, but per-turn weights adapt to measured
student/teacher disagreement instead of staying fixed. This is the inherited
adaptive baseline (SDAR/ATOD lineage).

## `atod` — fixed-time coefficient annealing + T-DUR

The canonical ATOD schedule: `coef_anneal_steps=80`, `kl_coef` 1.0 → 0.1,
`rl_coef` 1.0 → 2.0. Step 80 is a method contract shared across the paper
configurations, not a dataset-tuned value. The teacher weight anneals purely as a
function of the step count, independent of how the student is doing — which is
exactly the dependence `global-2` replaces with a measured outcome gap.

The trainer and turn-reweighting implementation are retained from the
TanQitai/ATOD code path. The paper calls the mechanism **T-DUR** (Turn-level
Disagreement-Uncertainty Reweighting); the implementation exposes it under the
historical `TIP` configuration namespace. This integration does not redefine its
formula, masks, normalization, or coefficients. Registered with T-DUR on
(`enable_tip=true`, `tip_rho=1.0`, `tip_min_turns=3`, `tip_mean_preserve=false`);
soft curriculum stays disabled.

## `global-2` — outcome-gap annealed OPD with irreversible handoff

This paper. Implemented on `main_sod` (`algorithm.gtl.enable=true`, with
`teacher_score` and `lambda_max`); the gate schedule and the weighted reverse-KL
loss live in `verl/trainer/ppo/gtl_gated_soft.py`.

The OPD term is scaled by the outcome gap `q_t = max(1 − p_{S,t}/p_T, 0)`, where
`p_{S,t}` is the student's trailing-5 mean success rate and `p_T` the teacher's
measured reference score. Once `p_{S,t}` crosses `p_T` the gate latches shut
permanently and the teacher forward is skipped outright, so the remaining steps
are plain GRPO.

`p_T` is a **measured constant per (dataset, teacher)**, not a method constant:
the registry never hard-codes it; the CLI looks it up in
`gtl_runner/teacher_scores.py`. The README explains how to measure it.

## Evaluation-only paths

Evaluation uses a checkpoint as the inference model and starts one independent
validation process per cell. The method ID selects the trainer used to construct
the evaluation command, but no training occurs. See `evaluation_protocols.md`.
