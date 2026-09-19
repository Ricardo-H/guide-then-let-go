# Guide, Then Let Go

**Outcome-Gap Annealed On-Policy Distillation for Sparse-Reward Agentic RL**

Official implementation. Paper: TBD.
Environments: **ALFWorld**, **WebShop**, **ScienceWorld**.

## Method

GRPO runs for the whole budget. The teacher is an extra KD term whose weight is
the outcome gap, removed permanently once the student catches up:

```
before handoff:  L_t = L_GRPO + λ_max · q_t · L_OPD
after handoff:   L_t = L_GRPO

q_t = max(1 − p_{S,t} / p_T, 0)
```

`L_OPD` is a reverse-KL (k3) against an external teacher, teacher log-probs
detached. `p_T` is the teacher's measured training success rate; `p_{S,t}` is the
student's over a trailing five-step window. The first time `p_{S,t} ≥ p_T` the
handoff latches irreversibly and the teacher forward pass is skipped entirely.

Controller [gtl_gated_soft.py](verl/trainer/ppo/gtl_gated_soft.py) →
[sod_ray_trainer.py](verl/trainer/ppo/sod_ray_trainer.py); KD loss in
[dp_actor.py](verl/workers/actor/dp_actor.py). Config namespace `algorithm.gtl.*`.

| `--method` | Trainer | Teacher | Teacher weight |
| --- | --- | :---: | --- |
| **`global-2`** | `main_sod` | yes | **ours** — gated on the outcome gap, irreversible handoff |
| `grpo_opd` | `main_sod` | yes | fixed |
| `sod` | `main_sod` | yes | per-turn, from measured disagreement |
| `atod` | `main_atod` | yes | fixed 80-step anneal + T-DUR |
| `grpo` | `main_ppo` | no | — (baseline and teacher training) |
| `prompt_only` | `main_ppo` | no | — (evaluation only) |

## Setup

Python 3.12 / PyTorch 2.8.0 (cu128) / vLLM 0.11.0 / FlashAttention 2.8.3.post1 /
Ray 2.50.0 / Transformers 4.57.3.

```bash
export GTL_ROOT=/path/to/guide-then-let-go
cd "$GTL_ROOT"
source scripts/gtl_env.sh          # paths, caches, JDK, conda env variables

scripts/gtl/build_env.sh gtl       # build the conda environment
scripts/gtl/setup_envs.sh all      # read-only dependency/asset check (INSTALL=1 to install)

python -m pytest tests -q          # CPU-only regression tests, no GPU or assets
```

`setup.py` is the dependency authority. Every launcher must
`source scripts/gtl_env.sh`, or the checkpoint root silently falls back to
`$GTL_ROOT/checkpoints` — check the `[paths] checkpoint root: ...` line the CLI
prints at startup. Runtime variables: [docs/deployment.md](docs/deployment.md).

## Datasets

Assets live under `$GTL_ROOT/data/`; `scripts/gtl/setup_envs.sh <dataset>`
validates them.

```bash
# ALFWorld
pip install alfworld==0.4.2 gymnasium==0.29.1 stable-baselines3==2.6.0
alfworld-download -f                          # -> data/alfworld/{json_2.1.1,logic,detectors}

# WebShop: follow https://github.com/princeton-nlp/WebShop
#   -> data/webshop/{items_shuffle_1000.json,items_ins_v2_1000.json,items_human_ins.json}
#   -> data/webshop/search_engine/indexes_1k/   (prebuilt Lucene index, OpenJDK 21)

# ScienceWorld: the wheel bundles scienceworld.jar, nothing to download
pip install scienceworld==1.2.3
python agent_system/environments/env_package/sciworld/gen_variations_idx.py
python scripts/gtl/download_rlvmr_index.py    # optional: RLVMR index ordering
```

| Dataset | Splits |
| --- | --- |
| ALFWorld | `eval_in_distribution` / `eval_out_of_distribution` (official `valid_seen` / `valid_unseen`) |
| WebShop | `default` |
| ScienceWorld | `seen` (3322/1661) / `unseen` (3322/1684) — the jar's own dev/test splits, `simplifications_preset=easy` |

WebShop's Lucene search runs in-process in each Ray worker; the pyserini version
must match the one the index was built with. ScienceWorld success is *real*
completion (`getCompleted() and score >= 100 and not truncated`); RLVMR's looser
criterion is still recorded as `rlvmr_success_rate`. Details:
[docs/evaluation_protocols.md](docs/evaluation_protocols.md).

## Checkpoints

Base models:

```bash
python scripts/gtl/download_models.py --root "$GTL_ROOT" --model all
```

Trained students and teachers (⚠️ **private repos, pending release**):

```bash
huggingface-cli download Ricardo-H/sciworld-teacher-1p5b-grpo-step150 \
  --local-dir "$GTL_ROOT/models/sciworld-teacher-1p5b-grpo-step150"
```

These are already merged to HF format and can be passed straight to `--teacher`,
or to `--student`/`--checkpoint` for evaluation.

## Protocol caliber

Training and evaluation run under one fixed caliber, set by the runner rather
than by each launcher, so a `--method` change is the only difference between two
runs. Three flags form a single measured unit — changing one changes the
protocol:

| Flag | Value | Why |
| --- | --- | --- |
| `algorithm.compute_mean_std_cross_steps` | `true` | Group mean/std are taken over every flattened row, so no row is normalized against statistics it is not part of. With `false`, a later-turn row outside the population divides by a group std of ~0 and the advantage explodes to ±1e5. |
| `actor_rollout_ref.rollout.multi_turn.enable` | `false` | Inert on this stack — the agent-system rollout drives its own turns, and `loss_mask` is materialized from `response_mask`, so both mask branches are the same tensor. Pinned explicitly to the caliber's value rather than left at a config default. |
| `actor_rollout_ref.rollout.reuse_weights_across_turns` | `false` | Each environment turn syncs FSDP→vLLM. `true` syncs once per rollout phase; the per-turn path also re-seeds the engine's CUDA RNG, so the sampling stream differs and this is not a free throughput knob. |

Measured end-to-end on WebShop 1.5B, same seed and batch, 5 environment seeds ×
1 rollout seed: **0.619** eval success on one GPU with the values above, against
**0.495** for `cross_steps=true` + `multi_turn.enable=true` +
`reuse_weights_across_turns=true`, and **0.644** for the original 8-GPU
reference. The runner applies these defaults to every method and dataset; a run
that needs the old caliber can still pass the overrides explicitly.

A caveat on that 0.619-vs-0.495 pair: those two runs differ in `multi_turn.enable`
and `reuse_weights_across_turns`, but `multi_turn.enable` is inert here, so
`reuse_weights_across_turns` is the only mechanical difference that survives
inspection. The gap has not been attributed to a mechanism beyond the RNG-stream
change noted above, so treat 0.619 as the measured outcome of this caliber rather
than as an explained effect.

`grpo` is plain GRPO. It carries no zero-variance advantage guard: that guard
existed to patch the `cross_steps=false` blowup, which `cross_steps=true`
removes structurally, so the guard would only ever fire on an empty population.
See [docs/method_provenance.md](docs/method_provenance.md) for the derivation.

## Evaluation

Evaluation takes **merged HF checkpoints only** and needs no training run first —
`--method prompt_only` against a base model is a valid end-to-end pipeline check.
Drop `--execute` for a dry run that prints the resolved command.

```bash
cd "$GTL_ROOT" && source scripts/gtl_env.sh

CK=<merged-hf-checkpoint>

scripts/gtl/eval_alfworld.sh --method global-2 \
  --student "$CK" --checkpoint "$CK" \
  --env-seeds 0 --rollout-seeds 0,1,2 \
  --splits eval_out_of_distribution,eval_in_distribution \
  --gpus 8 --val-size 128 --wandb offline --execute

# WebShop:      eval_webshop.sh  --env-seeds 0,1,2,3,4 --rollout-seeds 0
# ScienceWorld: eval_sciworld.sh --env-seeds 0 --rollout-seeds 0,1,2   # splits default to seen,unseen
```

A sharded FSDP checkpoint must be merged first:

```bash
./conda-envs/alfworld/bin/python scripts/model_merger.py merge \
  --backend fsdp --local_dir "$CK" --target_dir "$CK/hf_merged"
```

| Dataset | Fixed | Swept | Splits |
| --- | --- | --- | --- |
| ALFWorld | `env_seed=0` | rollout seed `0,1,2` | ID / OOD |
| WebShop | rollout seed `0` | env seed `0,1,2,3,4` | `default` |
| ScienceWorld | `env_seed=0` | rollout seed `0,1,2` | `seen` / `unseen` |

> ⚠️ **The error bars are not the same quantity.** ALFWorld and ScienceWorld
> sweep the rollout seed with `env.seed` pinned — **generation sampling noise**;
> WebShop sweeps the env seed — **task sampling noise**. Reading `±` side by side
> across datasets needs a footnote.

Each cell writes its own manifest, log, trajectories and `metrics.json`; the CLI
then writes `summary.json` (cells expected/completed/failed, mean, sample SD,
SEM) and `per_cell.tsv`. Failed cells stay explicit and do not block the rest.
`--student` must point at the merged directory, not the base model: the student
segment of the output path is `basename(--student)`.

## Training

Without `--execute` the CLI dry-runs and prints the resolved trainer command.
Non-empty checkpoint directories are refused unless `--resume`. Extra Hydra
overrides go after the CLI options (`++` for keys the CLI already sets).

**1. Train a teacher** — a smaller model, GRPO, same protocol, merged to HF.
Teachers are per-environment.

```bash
scripts/gtl/train_alfworld.sh --method grpo \
  --student /path/to/qwen2.5-1.5b-instruct \
  --seed 0 --gpus 8 --group-size 8 --train-size 16 --val-size 128 \
  --epochs 150 --wandb offline --execute
```

**2. Measure `p_T`** — the mean `episode/success_rate` over the teacher's own
training steps 146–150. A measurement, not a knob: it sets both the annealing
zero point and the handoff trigger, so an unregistered teacher is a hard error,
not a silent default.

```bash
python scripts/gtl/teacher_score.py "$WANDB_DIR"/offline-run-<...>   # exact
python scripts/gtl/teacher_score.py "$GTL_LOG_ROOT"/<...>/run.log    # 3 decimals
```

Register it in [gtl_runner/teacher_scores.py](gtl_runner/teacher_scores.py)
(preferred — records provenance and is injected automatically), or override once
with `++algorithm.gtl.teacher_score=<value>`.

**3. Train a student** — the wrappers take identical arguments.
`--allow-external-assets` is required when a model lives outside the repository.

```bash
scripts/gtl/train_alfworld.sh --method global-2 \
  --student /path/to/qwen2.5-7b-instruct \
  --teacher /path/to/alfworld-teacher \
  --seed 0 --gpus 8 --group-size 8 --train-size 16 --val-size 128 \
  --epochs 150 --wandb offline --allow-external-assets --execute

# train_webshop.sh / train_sciworld.sh: same flags, per-environment teacher
```

To switch baselines change `--method` only (and drop `--teacher` for `grpo`).
`train.parquet` holds 16 rows ⇒ `len(dataloader)=1` ⇒ `--epochs 150` is exactly
150 optimizer steps.

Confirm the schedule is live in `logs/_step_metrics/<run>.jsonl`: `gtl/q_applied`
(1.0 at step 1, then monotonically decreasing), `gtl/p_student`,
`gtl/handed_off`, and `timing_s/teacher_forward` (→ ~0 after handoff).

> **ScienceWorld** is CPU/JVM-bound, not GPU-bound: each env worker owns a py4j
> JVM and there are `train_size × group_size + val_size` of them (257 at bs16),
> so watch `pgrep -fc scienceworld` climb rather than the log. Out of memory:
> adjust `tensor_model_parallel_size` and `ppo_micro_batch_size_per_gpu` (neither
> changes the gradient math); do **not** touch `train_batch_size`,
> `ppo_mini_batch_size`, `group_size` or the length limits.

## Output layout

```text
${GTL_ROOT}/logs/<id>/{run.log,RUN_ARGV.txt}    trajectories/<id>/
${GTL_ROOT}/evaluations/<id>/{env-<e>/rollout-<r>/<split>/,summary.json,per_cell.tsv}
${GTL_CHECKPOINT_ROOT}/<id>/global_step_<n>/actor/

<id> = <dataset>/<method>/<student>/teacher-<teacher>/<run-id>
```

`grep '^step:' run.log` gives the per-step curve. ⚠️ Do **not** judge how far an
interrupted run got from `run.log` alone — subprocess stdout is block-buffered
and per-step metrics can be lost on SIGTERM
([docs/gtl_runtime.md](docs/gtl_runtime.md)).

## Documentation

[deployment.md](docs/deployment.md) (environment variables) ·
[gtl_runtime.md](docs/gtl_runtime.md) (runtime contract) ·
[method_provenance.md](docs/method_provenance.md) (method identity) ·
[evaluation_protocols.md](docs/evaluation_protocols.md) (protocols and grids) ·
[project_layout.md](docs/project_layout.md) ·
[env_package/SOURCE.md](agent_system/environments/env_package/SOURCE.md)

## Citation

```bibtex
@misc{gtl,
  title  = {Guide, Then Let Go: Outcome-Gap Annealed On-Policy Distillation
            for Sparse-Reward Agentic RL},
  year   = {2026},
  note   = {Preprint. Citation to be updated.}
}
```

## Acknowledgements and license

Built on [SDAR](https://github.com/ZJU-REAL/SDAR),
[verl-agent](https://github.com/langfengQ/verl-agent),
[veRL](https://github.com/volcengine/verl),
[ALFWorld](https://github.com/alfworld/alfworld),
[WebShop](https://github.com/princeton-nlp/WebShop) and
[SkillRL](https://github.com/aiming-lab/SkillRL).

The ScienceWorld environment is based on
[ScienceWorld](https://github.com/allenai/ScienceWorld) (Apache-2.0, © 2022
Cognitive AI Lab + Allen Institute for AI;
[arXiv:2203.07540](https://arxiv.org/abs/2203.07540)). Its agentic-RL protocol
and splits follow [RLVMR](https://github.com/Tencent/DigitalHuman/tree/main/RLVMR)
(Tencent; [arXiv:2507.22844](https://arxiv.org/abs/2507.22844)), rewritten here
onto verl-agent's Ray actor pattern. No RLVMR file is redistributed.

Released under the Apache License 2.0 ([LICENSE](LICENSE),
[Notice.txt](Notice.txt)).
