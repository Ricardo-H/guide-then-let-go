# Guide, Then Let Go

**Outcome-Gap Annealed On-Policy Distillation for Sparse-Reward Agentic RL**

Official implementation of *Guide, Then Let Go: Outcome-Gap Annealed On-Policy
Distillation for Sparse-Reward Agentic RL* (paper link: TBD).

We study on-policy distillation in **agentic reinforcement learning**, on three
interactive environments: **ALFWorld**, **WebShop** and **ScienceWorld**. This
repository contains the environments, the training and evaluation pipeline, and
the managed CLI used to produce every run in the paper.

## Method in brief

GRPO runs for the whole budget. The teacher is only an extra KD term whose weight
is driven by the **outcome gap** between student and teacher, and it is removed
permanently once the student catches up:

```
before handoff:  L_t = L_GRPO + λ_max · q_t · L_OPD
after handoff:   L_t = L_GRPO
```

`L_OPD` is a reverse-KL (k3 estimator) against an external teacher with the
teacher log-probs detached. The coefficient is **one scalar per step**,
`λ_t = λ_max · q_t` with `q_t = max(1 − p_{S,t} / p_T, 0)`, where `p_T` is the
teacher's measured training success rate and `p_{S,t}` is the student's success
rate over a trailing five-step window. The first time `p_{S,t} ≥ p_T` the handoff
latches irreversibly: `q_t = 0` from then on, the teacher forward pass is
**skipped entirely** rather than multiplied by zero, and the latch is persisted so
that resuming a run cannot silently re-enable the teacher.

Normalising by `p_T` makes `q_t` mean "fraction of teacher capability not yet
acquired", which also acts as a safety valve: when the teacher is not actually
stronger than the student, `q` collapses to 0 and the method degrades to plain
GRPO instead of inheriting the teacher's failure modes.

Implementation: the controller is
[verl/trainer/ppo/gtl_gated_soft.py](verl/trainer/ppo/gtl_gated_soft.py)
(`GTLSchedule`), wired into
[verl/trainer/ppo/sod_ray_trainer.py](verl/trainer/ppo/sod_ray_trainer.py), with
the KD loss in [verl/workers/actor/dp_actor.py](verl/workers/actor/dp_actor.py).
The method is abbreviated **GTL** (*Guide, Then Let go*) throughout the code and
configuration namespace (`algorithm.gtl.*`). See the paper for the derivation,
ablations and results.

## Repository layout

```text
<repo>/
├── gtl_runner/          # managed train/eval CLI (the only supported entry point)
│   ├── cli.py            #   command construction, run IDs, manifests, eval aggregation
│   ├── methods.py        #   method registry (the mathematical identity of each method)
│   ├── teacher_scores.py #   measured p_T registry
│   └── profiles.py       #   per-dataset profiles
├── verl/trainer/
│   ├── main_ppo.py       # GRPO and checkpoint evaluation
│   ├── main_sod.py       # our method and the OPD-family baselines
│   └── ppo/gtl_gated_soft.py   # the scheduler described above
├── agent_system/         # multi-turn rollout and task environments
│   └── environments/env_package/{alfworld,webshop,sciworld,search}/
├── scripts/gtl_env.sh   # persistent paths, caches, Java, conda environments
├── scripts/gtl/         # managed setup / train / eval entry points
├── configs/  docs/  tests/  services/  tools/
```

Datasets, model weights, checkpoints and run outputs are **not** part of this
repository. At runtime they are created under `$GTL_ROOT` (`data/`, `models/`,
`logs/`, `evaluations/`, `trajectories/`, `wandb/`, `cache/`, `conda-envs/`), and
checkpoints under `$GTL_CHECKPOINT_ROOT` — see
[docs/deployment.md](docs/deployment.md).

## Installation

Verified stack: Python 3.12 / PyTorch 2.8.0 (CUDA 12.8) / vLLM 0.11.0 /
FlashAttention 2.8.3.post1 / Ray 2.50.0 / Transformers 4.57.3.

```bash
export GTL_ROOT=/path/to/guide-then-let-go
cd "$GTL_ROOT"
source scripts/gtl_env.sh        # persistent paths + per-dataset conda env variables

scripts/gtl/build_env.sh gtl     # build an environment from scratch
scripts/gtl/setup_envs.sh all    # read-only dependency/asset check; INSTALL=1 to install

python -m pytest tests -q         # CPU-only regression tests (~20s), no GPU or assets
```

`setup.py` is the authority for runtime dependencies. `gtl_env.sh` exports the
data / model / checkpoint / evaluation / trajectory / log / W&B / HF / pip / Java
paths, adds the repository to `PYTHONPATH`, and loads `.secrets/wandb.env` if you
create one. **Launch scripts must `source scripts/gtl_env.sh`**, or the
checkpoint root silently falls back to `$GTL_ROOT/checkpoints`; the CLI prints
`[paths] checkpoint root: ...` at startup — check that line first. Deployment
pitfalls are in [docs/deployment.md](docs/deployment.md).

## Dataset preparation

Assets live under `$GTL_ROOT/data/` and are validated by
`scripts/gtl/setup_envs.sh <dataset>`.

**ALFWorld** — `pip install alfworld==0.4.2 gymnasium==0.29.1
stable-baselines3==2.6.0`, then `alfworld-download -f`. Persistent assets are
`data/alfworld/{json_2.1.1,logic,detectors}/`, exported as `ALFWORLD_DATA`. We use
the oracle/text controller, so no visual reasoning is involved. Splits: one
training set plus `eval_in_distribution` / `eval_out_of_distribution` (the
official `valid_seen` / `valid_unseen`).

**WebShop** — follow upstream [WebShop](https://github.com/princeton-nlp/WebShop)
to obtain `data/webshop/{items_shuffle_1000.json,items_ins_v2_1000.json,items_human_ins.json}`
and a prebuilt Lucene index at `search_engine/indexes_1k/`. Search runs
**in-process** inside each Ray worker via Lucene — there is no separate search
service. Requires OpenJDK 21 (`JAVA_HOME` is set by `gtl_env.sh`). The
Lucene/pyserini version must match the version the index was built with; use
`WEBSHOP_SEARCH_ENGINE` to switch index directories.

**ScienceWorld** — the simulator is `pip install scienceworld==1.2.3`; the wheel
**bundles `scienceworld.jar`**, so nothing needs to be downloaded or compiled.
Each env worker starts its own JVM via py4j. Task/variation splits are generated
from the jar rather than checked in:

```bash
scripts/gtl/setup_envs.sh sciworld            # validate wheel / jar / JDK / variations
python agent_system/environments/env_package/sciworld/gen_variations_idx.py   # regenerate

# Optional, only for RLVMR-comparable evaluation (see the note below):
python scripts/gtl/download_rlvmr_index.py
```

| `--splits` | train | test | meaning |
| --- | ---: | ---: | --- |
| `seen` | 3322 | 1661 | seen tasks, held-out variations (the jar's **dev** split) |
| `unseen` | 3322 | 1684 | seen tasks, unseen variations (the jar's **test** split) |

Both share one training set; the default evaluation grid is `seen,unseen` × 3
rollout seeds = 6 cells. `seen`/`unseen` are ScienceWorld's own dev/test splits
(29 tasks, excluding `use-thermometer`), not splits we constructed.
`simplifications_preset=easy` is fixed throughout — scores under different
presets are not comparable.

> The environment wrapper is our own implementation on Ray actors; the
> experimental *protocol* (task set, splits, step limits, reward) follows RLVMR so
> the baselines are comparable to its Table 1. The success criterion is tightened
> to *real* completion (`getCompleted() and score >= 100 and not truncated`) to
> close the "spam `wait` until the simulator truncates and count accumulated
> partial credit as success" path. RLVMR's original criterion is still recorded as
> `rlvmr_success_rate` for comparison. **No RLVMR file is redistributed here** —
> our variation index is generated from the jar, and evaluating in *their* index
> ordering is opt-in via `scripts/gtl/download_rlvmr_index.py`, which fetches
> their file from upstream and verifies its sha256. Full provenance and a
> measured per-item diff are in
> [env_package/SOURCE.md](agent_system/environments/env_package/SOURCE.md).
> The code also contains a non-default `unseen_task` split (RLVMR's L2, with its
> own training set) that is **outside the scope of this work**.

<details>
<summary><b>Search-QA (not a main environment; code retained)</b></summary>

Search-QA is not one of our main environments: no available teacher is stronger
than the student, so our gate collapses to zero within a few steps and the method
degrades to plain GRPO. It therefore serves only as a safety/degeneracy check and
cannot support a distillation-gain claim. The environment and managed CLI still
work.

A vendored, compatible SkyRL-Gym subset plus the Search-R1 parquet schema and an
E5/FAISS retriever. Runtime assets are not checked in; public sources and
immutable Hub revisions are recorded in `scripts/gtl/assets_search.json`:

```bash
python scripts/gtl/download_search_assets.py --root "$GTL_ROOT"
python scripts/gtl/download_models.py --root "$GTL_ROOT" --model all
```

The retriever is `intfloat/e5-base-v2` + `e5_Flat.index` + `wiki-18.jsonl`, top-k
3, with `SEARCH_URL` defaulting to `http://127.0.0.1:8000/retrieve`. Both training
and evaluation must be wrapped in `scripts/gtl/with_search_retriever.sh`, which
starts a scoped retriever, waits for its health check, then execs the managed
command and tears down only the retriever it started.

</details>

## Training

```bash
source scripts/gtl_env.sh
python -m gtl_runner.cli methods     # full registry
```

| Method | Trainer | External teacher | Notes |
| --- | --- | :---: | --- |
| **`global-2`** | `main_sod` | yes | **our method**: outcome-gap annealing + irreversible handoff |
| `grpo` / `grpo_zvar` | `main_ppo` | no | GRPO baseline / teacher training |
| `grpo_opd` | `main_sod` | yes | fixed-weight OPD baseline (the "pure OPD" rows) |
| `sod` | `main_sod` | yes | adaptive step-wise OPD baseline |
| `atod` | `main_atod` | yes | fixed-time coefficient annealing + T-DUR baseline |
| `prompt_only` | `main_ppo` | no | evaluation only, not trainable |

That is the whole registry. The three baselines differ in *how the teacher
weight is set*, which is the axis the paper's comparison turns on: `grpo_opd`
holds it fixed, `sod` adapts it per turn to measured disagreement, and `atod`
anneals it on a fixed step schedule. `global-2` replaces all three with a gate
driven by the measured outcome gap. Each method's mathematical identity (KL
handling, coefficients, schedule) is declared explicitly in
[gtl_runner/methods.py](gtl_runner/methods.py); the CLI never rewrites it
silently.

Without `--execute` the CLI performs a dry run and prints the fully resolved
trainer command — run that first. Non-empty checkpoint directories are protected
by default; `--resume` continues from the newest valid checkpoint. Extra Hydra
overrides may be appended after the CLI options (use `++` for keys the CLI
already sets).

> ⚠️ The managed GRPO baseline is `grpo_zvar` for ALFWorld and WebShop
> (zero-variance groups get zero advantage; otherwise byte-for-byte identical to
> `grpo`), and `grpo` for ScienceWorld — there
> `use_invalid_action_penalty=false`, so the trigger condition cannot occur, and
> this keeps the numbers word-for-word comparable to RLVMR Table 1. Rationale in
> [docs/method_provenance.md](docs/method_provenance.md).

### Training a teacher

A teacher is just a smaller model trained with GRPO under the same protocol,
merged to HF format. Do this first: the student run needs both the merged
checkpoint and the `p_T` measured from this run.

```bash
scripts/gtl/train_alfworld.sh --method grpo_zvar \
  --student /path/to/models/qwen2.5-1.5b-instruct \
  --seed 0 --gpus 8 --group-size 8 --train-size 16 --val-size 128 \
  --epochs 150 --wandb offline --execute

# merge the final checkpoint to HF format -- this directory is the teacher
CK=${GTL_CHECKPOINT_ROOT}/alfworld/grpo_zvar/qwen2.5-1.5b-instruct/teacher-none/<run-id>/global_step_150/actor
./conda-envs/alfworld/bin/python scripts/model_merger.py merge \
  --backend fsdp --local_dir "$CK" --target_dir "$CK/hf_merged"
```

Swap `train_alfworld.sh` for `train_webshop.sh` / `train_sciworld.sh` /
`train_search.sh` to produce a teacher for another dataset — a teacher is
per-environment, so an ALFWorld teacher is not a WebShop teacher even at the
same size.

### Teacher reference score `p_T`

`p_T` is a **measurement, not a tuning knob**: the mean `episode/success_rate`
over the last five training steps (146–150) of the teacher's own GRPO run — the
same metric the controller consumes on the student side, otherwise the gate's
zero point is undefined. It is **not** an OOD eval-panel number.

Measure it from the teacher run itself, before training a student against that
teacher:

```bash
# exact values, from the teacher run's offline W&B directory
python scripts/gtl/teacher_score.py "$WANDB_DIR"/offline-run-<...>

# or 3-decimal values, from the teacher run's console log
python scripts/gtl/teacher_score.py "$GTL_LOG_ROOT"/<...>/run.log
# episode/success_rate over steps 146-150: 0.75, 0.805, 0.602, 0.727, 0.734
# teacher_score (p_T) = 0.7236
```

Then make it available to the CLI in one of two ways:

1. **Register it** in
   [gtl_runner/teacher_scores.py](gtl_runner/teacher_scores.py) — preferred,
   because it records the provenance alongside the value and the CLI then
   injects it automatically, keyed on (dataset, teacher path). Registry keys
   match a *path segment*, not the basename, because checkpoints land in
   `<run>/global_step_<n>/actor/huggingface` and two teachers for the same
   dataset routinely share a basename.
2. **Override it once** by appending `++algorithm.gtl.teacher_score=<value>` to
   a train command. The CLI skips auto-injection when this override is present.
   Use this for a one-off; do not use it to paper over an unregistered teacher.

**An unregistered teacher is a hard error, not a silent default** — the CLI
refuses to build the command and prints the registry. That is deliberate:
`p_T` sets both the annealing zero point **and** the handoff trigger, so a
wrong value does not merely under-dose the KD term, it hands off permanently
early.

### Training commands

The wrappers take identical arguments; the only per-dataset difference is the
teacher path, and `p_T` is resolved as above.
`--allow-external-assets` is required when the teacher or student lives outside
the repository, since preflight rejects external assets by default.

```bash
cd "$GTL_ROOT" && source scripts/gtl_env.sh

# ALFWorld
scripts/gtl/train_alfworld.sh --method global-2 \
  --student /path/to/models/qwen2.5-7b-instruct \
  --teacher /path/to/teachers/q25_1p5b_grpo_step150 \
  --seed 0 --gpus 8 --group-size 8 --train-size 16 --val-size 128 \
  --epochs 150 --wandb offline --allow-external-assets --execute

# WebShop
scripts/gtl/train_webshop.sh --method global-2 \
  --student /path/to/models/qwen2.5-7b-instruct \
  --teacher /path/to/teachers/webshop/hf_merged_step150/grpo \
  --seed 0 --gpus 8 --group-size 8 --train-size 16 --val-size 128 \
  --epochs 150 --wandb offline --allow-external-assets --execute

# ScienceWorld
scripts/gtl/train_sciworld.sh --method global-2 \
  --student /path/to/models/qwen2.5-7b-instruct \
  --teacher /path/to/teachers/sciworld-teacher-1p5b-grpo-s0-v4/global_step_150 \
  --seed 0 --gpus 8 --group-size 8 --train-size 16 --val-size 128 \
  --epochs 150 --wandb offline --allow-external-assets --execute
```

Drop `--execute` for a dry run. To switch baselines, change `--method` only (and
drop `--teacher` for `grpo_zvar` / `grpo`); everything else stays fixed.
`train.parquet` holds 16 rows ⇒ `len(dataloader)=1` ⇒ `--epochs 150` is exactly
150 optimizer steps.

Once a run is up, confirm the schedule is live via
`logs/*/_step_metrics/<run>.jsonl`: `gtl/q_applied` (1.0 at step 1, then
monotonically decreasing), `gtl/p_student`, `gtl/handed_off`, and
`timing_s/teacher_forward` (should drop to ~0 after handoff).

> **Two ScienceWorld-specific notes.** (1) The bottleneck is CPU/JVM, not GPU —
> each env worker owns a py4j JVM and there are `train_size × group_size +
> val_size` of them (257 at bs16), so after launching watch `pgrep -fc
> scienceworld` climb rather than waiting on the log. (2) The budget is a fixed
> 150 steps, not a fixed sample count, so enlarging the batch only makes it
> slower — and bs16 is RLVMR's original setting. If you run out of memory, adjust
> `tensor_model_parallel_size` and `ppo_micro_batch_size_per_gpu` (neither changes
> the gradient math); do **not** touch `train_batch_size`, `ppo_mini_batch_size`,
> `group_size` or the length limits.

Outputs (`<id>` = `<dataset>/<method>/<student>/teacher-<teacher>/<run-id>`):

```text
${GTL_ROOT}/logs/<id>/run.log             # grep '^step:' for the per-step curve
${GTL_ROOT}/logs/<id>/RUN_ARGV.txt        # full argv, for reproduction and diffing
${GTL_CHECKPOINT_ROOT}/<id>/global_step_{10..150}/actor/
```

## Evaluation

Evaluation accepts **merged HF checkpoints only**. Protocol definitions are in
[docs/evaluation_protocols.md](docs/evaluation_protocols.md).

| Dataset | Fixed | Swept | Splits |
| --- | --- | --- | --- |
| ALFWorld | `env_seed=0` | rollout seed `0,1,2` | ID / OOD |
| WebShop | rollout seed `0` | env seed `0,1,2,3,4` | `default` |
| ScienceWorld | `env_seed=0` | rollout seed `0,1,2` | `seen` / `unseen` |

> ⚠️ **The two error bars are not the same quantity.** ALFWorld and ScienceWorld
> sweep the rollout seed with `env.seed` pinned, measuring **generation sampling
> noise**; WebShop sweeps the env seed, measuring **task sampling noise**. Any
> side-by-side reading of `±` across datasets needs a footnote.

Merge first, then evaluate (merging is skipped if `hf_merged` already exists):

```bash
M=global-2
CK=${GTL_CHECKPOINT_ROOT}/alfworld/$M/qwen2.5-7b-instruct/teacher-q25_1p5b_grpo_step150/<run-id>/global_step_150/actor

./conda-envs/alfworld/bin/python scripts/model_merger.py merge \
  --backend fsdp --local_dir "$CK" --target_dir "$CK/hf_merged"

scripts/gtl/eval_alfworld.sh --method "$M" \
  --student "$CK/hf_merged" --checkpoint "$CK/hf_merged" \
  --env-seeds 0 --rollout-seeds 0,1,2 \
  --splits eval_out_of_distribution,eval_in_distribution \
  --run-id "<run-id>-eval" \
  --gpus 8 --val-size 128 --wandb offline --execute

# WebShop:      eval_webshop.sh  --env-seeds 0,1,2,3,4 --rollout-seeds 0
# ScienceWorld: eval_sciworld.sh --env-seeds 0 --rollout-seeds 0,1,2   # default splits are seen,unseen
```

Pointing `--student` at the merged directory rather than the base model is
deliberate: the student segment of the `evaluations/` path is derived from
`basename(--student)`.

Every evaluation cell writes its own manifest, log, status, trajectories and
`metrics.json`. After all cells run, the CLI writes `summary.json` (expected /
completed / failed cells, checkpoint identity, primary metric, mean, sample SD,
SEM) and `per_cell.tsv` (one row per `(split, env_seed, rollout_seed)`). Failed
cells stay explicit in the summary and do not block the remaining cells.

## Output layout

```text
${GTL_ROOT}/
├── data/  models/  wandb/  cache/  conda-envs/
├── logs/<dataset>/<method>/<student>/teacher-<teacher>/<run-id>/
├── trajectories/<id>/
└── evaluations/<id>/{env-<e>/rollout-<r>/<split>/, summary.json, per_cell.tsv}

${GTL_CHECKPOINT_ROOT}/<id>/global_step_<n>/actor/
```

Checkpoints, logs and trajectories from one training invocation share a
timestamped `run_id` (`train-YYYYMMDDTHHMMSSZ-s<seed>-<host>`, or set `--run-id`
explicitly). An existing non-empty `run_id` is refused by default; continuing a
run requires both `--run-id` and `--resume`.

> ⚠️ **Do not judge how far an interrupted run got from `run.log` alone** —
> subprocess stdout is block-buffered, so per-step metrics can be lost entirely on
> SIGTERM. Recovery procedure in [docs/gtl_runtime.md](docs/gtl_runtime.md).

## Weights & Biases

The entity is read from `WANDB_ENTITY` (we keep it in an untracked
`.secrets/wandb.env`, which `gtl_env.sh` loads if present). Managed runs write
only to the project uniquely determined by
[gtl_runner/profiles.py](gtl_runner/profiles.py), pinned by
`tests/trainer/test_gtl_runner.py::test_canonical_wandb_projects_are_pinned`:

| Dataset | Training | Evaluation |
| --- | --- | --- |
| ALFWorld | `opd2_alfworld` | `opd2_alfworld_eval` |
| WebShop | `opd2_webshop` | `opd2_webshop_eval` |
| ScienceWorld | `opd2_sciworld` | `opd2_sciworld_eval` |

Training and evaluation are separated because one managed evaluation expands into
many single-step runs, which would drown the training curves. (Search-QA has
`opd2_search` / `opd2_search_eval`.)

> ⚠️ **`wandb sync -p <project>` overrides the `trainer.project_name` a run
> declared for itself.** Do not add `-p` casually when syncing by hand.

## Documentation

- [docs/gtl_runtime.md](docs/gtl_runtime.md) — runtime contract: seed behaviour,
  external-teacher vocabulary compatibility, multi-turn loss masking, JVM limits,
  W&B fallback, `run.log` buffering.
- [docs/method_provenance.md](docs/method_provenance.md) — algorithmic origin and
  differences for each method ID.
- [docs/evaluation_protocols.md](docs/evaluation_protocols.md) — evaluation
  protocols and seed grids.
- [docs/deployment.md](docs/deployment.md) — deployment and environment-variable
  reference.
- [docs/project_layout.md](docs/project_layout.md) — directory responsibilities and
  authoritative conda environment paths.
- [env_package/SOURCE.md](agent_system/environments/env_package/SOURCE.md) —
  upstream origin and per-item differences for the environment packages
  (especially ScienceWorld).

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

This project is built on [SDAR](https://github.com/ZJU-REAL/SDAR),
[verl-agent](https://github.com/langfengQ/verl-agent),
[veRL](https://github.com/volcengine/verl),
[ALFWorld](https://github.com/alfworld/alfworld),
[WebShop](https://github.com/princeton-nlp/WebShop),
[SkillRL](https://github.com/aiming-lab/SkillRL) and
[Search-R1](https://github.com/PeterGriffinJin/Search-R1). We thank their authors.

The ScienceWorld environment is based on
[ScienceWorld](https://github.com/allenai/ScienceWorld) (Apache-2.0, © 2022
Cognitive AI Lab + Allen Institute for AI; Wang, Jansen, Côté, Ammanabrolu,
*ScienceWorld: Is your Agent Smarter than a 5th Grader?*, EMNLP 2022,
[arXiv:2203.07540](https://arxiv.org/abs/2203.07540)). Its agentic-RL wrapper and
splits come from
[RLVMR](https://github.com/Tencent/DigitalHuman/tree/main/RLVMR) (Tencent;
[arXiv:2507.22844](https://arxiv.org/abs/2507.22844)), rewritten here into
verl-agent's Ray actor pattern. That wrapper does **not** come from verl-agent,
whose `env_package` contains no `sciworld` — see
[env_package/SOURCE.md](agent_system/environments/env_package/SOURCE.md).

Released under the Apache License 2.0 (see [LICENSE](LICENSE) and
[Notice.txt](Notice.txt)), which is also the license of the veRL code this
repository derives from.
