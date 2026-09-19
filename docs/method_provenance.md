# Method Provenance

This document records where each training/evaluation method in this
release comes from: the canonical method ID, the trainer module that
implements it, whether it needs an external teacher, and its upstream origin.
The canonical registry is `gtl_runner/methods.py`; this file explains that
registry in terms of the project lineage.

## Lineage summary

GTL is layered on three upstream RL-for-LLM projects, all Apache-2.0:

- **veRL** (Bytedance) — base trainer/worker/Hydra infrastructure and GRPO.
- **SDAR** (ZJU-REAL) — on-policy distillation (OPD/SDAR) trainers and the
  gated teacher-learning (GTL) family. The installable package is still named
  `sdar`.
- **verl-agent / GiGPO** (NTU) — multi-turn agent rollout and the GiGPO core.

GTL (this project) contributes the outcome-gap annealed distillation trainer
with its irreversible handoff, and the managed runtime. See `../Notice.txt` for the full license
inventory.

## Canonical method registry

The `gtl_runner` CLI exposes a fixed set of method IDs. Each maps to a veRL
trainer module and a set of Hydra overrides. `python -m gtl_runner.cli
methods` lists the IDs.

| Method ID | Trainer module | External teacher | Trainable | Origin |
|---|---|:--:|:--:|---|
| `prompt_only` | `verl.trainer.main_ppo` | no | no (eval only) | veRL inference/eval path |
| `grpo` | `verl.trainer.main_ppo` | no | yes | GRPO (veRL) |
| `grpo_zvar` | `verl.trainer.main_ppo` | no | yes | GRPO + zero-variance advantage zeroing (weak-base stabilization); `grpo` unchanged |
| `grpo_opd` | `verl.trainer.main_sod` | yes | yes | Fixed-weight advantage-space GRPO+OPD (uniform mode) |
| `sod` | `verl.trainer.main_sod` | yes | yes | Adaptive step-wise OPD (SDAR/ATOD lineage) |
| `atod` | `verl.trainer.main_atod` | yes | yes | ATOD fixed-time coefficient annealing + T-DUR |
| `global-2` | `verl.trainer.main_sod` | yes | yes | This paper: outcome-gap annealed OPD with irreversible handoff |

`prompt_only` exists for evaluation: it loads a checkpoint and runs inference
without training. All other methods except `grpo` / `grpo_zvar` require an
external teacher model (`--teacher`).

## Method details

### `grpo` — Group Relative Policy Optimization
- **Origin:** veRL's `main_ppo` GRPO path.
- **Role in this project:** Used as a no-teacher baseline and for teacher
  training (a trained GRPO student or teacher is later used as the
  distillation teacher for OPD/ATOD).
- **Notes:** The paper-scale teacher references are under
  `examples/grpo_teacher_trainer/`. The managed entry point is
  `scripts/gtl/train_alfworld.sh --method grpo` / `train_webshop.sh`.

### `grpo_zvar` — GRPO with zero-variance advantage zeroing
- **Origin:** identical to `grpo` (`main_ppo`, same KL identity), plus one
  Hydra switch `algorithm.zero_variance_advantage=true`.
- **What it changes vs GRPO:** GRPO computes `adv = (score − group_mean) /
  (group_std + epsilon)` with `epsilon = 1e-6`. When a group near-totally fails
  a task its reward std collapses to ~0; any per-token penalty (e.g. the -0.1
  invalid-action penalty) then becomes `-0.1 / 1e-6 = -100000`. `grpo_zvar`
  instead sets the advantage to **0** for any group whose std < 1e-4 — a
  zero-variance group carries no learnable relative signal, so 0 is the correct
  std→0 limit, not a ±1e5 artifact of `epsilon`.
- **Why it is still GRPO (and not Dr.GRPO):** the divide-by-std normalization
  `(score − mean) / (std + epsilon)` is untouched for all non-degenerate groups,
  as is the actor KL-to-reference identity. Dr.GRPO (arXiv:2503.20783) removes
  the divide-by-std entirely — a different estimator; `grpo_zvar` does not.
- **Motivation (measured):** the gemma-4-E2B WebShop `grpo` run
  (`grpo-e2b-webshop-20260910T075609Z`) diverged — `advantages/min = -100000` in
  125/130 steps (96%), `grad_norm` reaching 1.46e6, final val/success 0.8%.
- **Not just a weak-base variant — managed `grpo` hits this on ALFWorld at every
  step.** `BASE_OVERRIDES` sets
  `algorithm.compute_mean_std_cross_steps=false` (`gtl_runner/cli.py`, for
  **all** methods), so the group mean/std are computed over the de-duplicated
  population (the first turn of each trajectory) while the normalization is
  applied to all flattened turns. The invalid-action penalty is billed per row,
  so a later-turn row outside the statistics population gets
  `(-0.1 − 0) / (0 + 1e-6) = -1e5`; `grad_clip=1.0` then compresses the real
  policy gradient by orders of magnitude. Same-model, same-seed A/B on
  qwen2.5-1.5b-instruct / ALFWorld / seed 1, 2026-09-14:

  | | `grpo` | `grpo_zvar` |
  |---|---|---|
  | `critic/advantages/min` | -100000 (10/10 steps) | -2.475 (0 blowups) |
  | `actor/grad_norm` | 772 – 20610 | 0.61 – 1.57 |
  | `timing_s/step` | ~250 s | ~133 s |

  **New managed GRPO training should therefore use `grpo_zvar`.** `grpo` is left
  untouched so the 25 historical baselines predating the flag (0/150 steps hit)
  stay reproducible. Other methods take
  `algorithm.zero_variance_advantage=true` as an appended override, appended as
  a trailing Hydra argument to any managed train command.

  Same config on qwen2.5 **WebShop** survives because those groups retain real
  variance, so std-collapse is rare and the -1e5 samples are diluted — the
  ALFWorld blowup above is driven by the per-row invalid-action penalty landing
  outside the cross-step statistics population, which WebShop does not
  reproduce. `grpo_zvar` is the explicitly-recorded stabilized variant; `grpo`
  stays byte-identical wherever std stays above 1e-4.
- **Notes:** default is off (`zero_variance_advantage: False` in
  `ppo_trainer.yaml`), so `grpo` reproduces exactly. Entry point:
  `scripts/gtl/train_webshop.sh --method grpo_zvar`.

### `grpo_opd` — Fixed-weight advantage-space GRPO + OPD
- **Origin:** the `main_sod` path with `opd_only=false`, `mode=uniform`,
  `opd_coef=1.0`.
- **Role:** The fixed-weight GRPO+OPD baseline. The teacher contributes a
  constant-coefficient token-level advantage term for the whole run — no
  schedule and no gate. This is the "pure OPD" row in the paper's main tables
  (ALFWorld 51.04 / 50.00 / 68.23, WebShop 47.13 / 44.53 / 64.03, ScienceWorld
  61.97 / 62.00 / 55.97).
- **Naming:** registered as `grpo_opd`, not `sod_grpo_opd`. The `sod_` prefix
  invited reading it as a SOD variant when it is the *uniform* counterpart to
  `sod`. The legacy project used `pure_opd` for a loss-space KD objective;
  that ID stays unregistered so unlike algorithms cannot share a name.

### `sod` — Adaptive step-wise OPD
- **Origin:** `main_sod` with `mode=stepwise`, `epsilon=1e-6`, `delta=0.2`,
  `skill_all=false`. Same advantage-space advantage as `grpo_opd`, but per-turn
  weights adapt to measured student/teacher disagreement instead of staying
  fixed.
- **Role:** The inherited adaptive step-wise baseline (SDAR/ATOD lineage).
- **Provenance caveat:** the ALFWorld runs for this baseline are split across
  the `g53` and local `sod_stepwise` trees and most are `step_90` only. Merging
  or re-running them is required before freezing any table row built on them.

### `atod` — Fixed-time coefficient annealing + T-DUR
- **Origin:** the canonical ATOD coefficient schedule — `coef_anneal_steps=80`,
  `kl_coef: 1.0 -> 0.1`, `rl_coef: 1.0 -> 2.0`. Step 80 is a method contract
  shared across the paper configurations, not a dataset-tuned value.
- **Role:** The time-scheduled contrast case. The teacher weight anneals purely
  as a function of the training step count, independent of how the student is
  actually doing — which is exactly the dependence `global-2` replaces with a
  measured outcome gap.
- The trainer and turn-reweighting implementation are retained directly from
  the TanQitai/ATOD code path. The paper calls the mechanism **T-DUR**
  (Turn-level Disagreement-Uncertainty Reweighting); the implementation exposes
  it under the historical `TIP` configuration namespace. This integration does
  not redefine its formula, masks, normalization, or coefficients.
- Registered with T-DUR on (`enable_tip=true`, `tip_rho=1.0`,
  `tip_min_turns=3`, `tip_mean_preserve=false`); soft curriculum remains
  disabled.
- External-teacher vocabulary compatibility is enforced before workers start
  (see `docs/gtl_runtime.md`): when the student vocabulary is larger than the
  teacher's, the rollout is restricted to token IDs valid for both models.

### `global-2` — Outcome-gap annealed OPD with irreversible handoff
- **Origin:** this paper. Implemented on `main_sod`
  (`algorithm.gtl.enable=true`, with `teacher_score`, `lambda_max`); the gate
  schedule and the weighted reverse-KL loss live in
  `verl/trainer/ppo/gtl_gated_soft.py`.
- **Role:** The main method. The OPD term is scaled by the outcome gap
  `q_t = max(1 - p_{S,t}/p_T, 0)`, where `p_{S,t}` is the student's trailing-5
  mean success rate and `p_T` the teacher's measured reference score. Once
  `p_{S,t}` crosses `p_T` the gate latches shut permanently and the teacher
  forward is skipped outright, so the remaining steps are plain GRPO.
- **`p_T` is a measured constant per (dataset, teacher)**, not a method
  constant: the registry never hard-codes it; the CLI looks it up in
  `gtl_runner/teacher_scores.py`. See the README for how to measure it.

## Algorithm-to-trainer mapping (implementation)

- `verl/trainer/main_ppo.py` — GRPO training and checkpoint evaluation.
- `verl/trainer/main_sod.py` — OPD / GRPO-OPD / GTL training (the SDAR
  trainer family).
- `verl/trainer/main_atod.py` — ATOD coefficient annealing and optional T-DUR/TIP.
- `verl/trainer/ppo/` — the per-method Ray trainer implementations
  (`atod_ray_trainer.py`, `sod_ray_trainer.py`, `ray_trainer.py`,
  `rlsd_ray_trainer.py`, `skillsd_ray_trainer.py`, `tcod_ray_trainer.py`,
  `gtl_gated_soft.py`).

## Evaluation-only paths

Evaluation uses a checkpoint as the inference model and starts one
independent validation process per requested environment seed. The method ID
selects the trainer used to construct the evaluation command, but no training
occurs. See `evaluation_protocols.md` for the per-task protocols and
aggregate-output contract.

## Search-QA methods

The complete Search environment (including its vendored SkyRL-Gym subset) was
selectively imported from the ATOD upstream history at commit `5843790`; its
core `envs.py` and `projection.py` are byte-identical to the proven OPID copies.
The managed runner exposes Search-QA for dry runs and training/evaluation once
its external assets and retriever are available. Source integration and CPU
unit tests are complete, and the deployment has passed real retrieval, an
environment episode, one-step GPU GRPO, checkpoint save, FSDP-to-HF merge, and
merged-checkpoint load. Formal teacher training and the managed evaluation cells
are still in progress. Until those complete, describe Search-QA as **integrated
and runtime-smoke verified, with formal training/evaluation pending**, rather
than as a supported formal result.
