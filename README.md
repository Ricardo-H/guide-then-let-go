# Guide, Then Let Go

**Outcome-Gap Annealed On-Policy Distillation for Sparse-Reward Agentic RL**

Official implementation (paper link: TBD). On-policy distillation for agentic RL
on three interactive environments: **ALFWorld**, **WebShop**, **ScienceWorld**.
Contains the environments, the training and evaluation pipeline, and the managed
CLI used for every run in the paper.

## Method

GRPO runs for the whole budget. The teacher is an extra KD term whose weight is
driven by the **outcome gap**, and it is removed permanently once the student
catches up:

```
before handoff:  L_t = L_GRPO + λ_max · q_t · L_OPD
after handoff:   L_t = L_GRPO

q_t = max(1 − p_{S,t} / p_T, 0)
```

`L_OPD` is a reverse-KL (k3 estimator) against an external teacher with teacher
log-probs detached. `p_T` is the teacher's measured training success rate;
`p_{S,t}` is the student's over a trailing five-step window. The first time
`p_{S,t} ≥ p_T` the handoff latches irreversibly: the teacher forward pass is
**skipped entirely** rather than multiplied by zero, and the latch is persisted
so resuming cannot silently re-enable the teacher. Normalising by `p_T` makes
`q_t` mean "fraction of teacher capability not yet acquired", which doubles as a
safety valve — against a teacher that is not actually stronger, `q` collapses to
0 and the method degrades to plain GRPO.

Controller: [gtl_gated_soft.py](verl/trainer/ppo/gtl_gated_soft.py)
(`GTLSchedule`), wired into
[sod_ray_trainer.py](verl/trainer/ppo/sod_ray_trainer.py), KD loss in
[dp_actor.py](verl/workers/actor/dp_actor.py). Abbreviated **GTL** throughout the
code and config namespace (`algorithm.gtl.*`).

## Layout

```text
<repo>/
├── gtl_runner/          # managed train/eval CLI -- the only supported entry point
│   ├── cli.py            #   command construction, run IDs, manifests, eval aggregation
│   ├── methods.py        #   method registry (the identity of each method)
│   ├── teacher_scores.py #   measured p_T registry
│   └── profiles.py       #   per-dataset profiles
├── verl/trainer/
│   ├── main_ppo.py       # GRPO and checkpoint evaluation
│   ├── main_sod.py       # our method and the OPD-family baselines
│   ├── main_atod.py      # the ATOD baseline
│   └── ppo/gtl_gated_soft.py
├── agent_system/         # multi-turn rollout and task environments
│   └── environments/env_package/{alfworld,webshop,sciworld,search}/
├── scripts/gtl_env.sh   # persistent paths, caches, Java, conda environments
├── scripts/gtl/         # managed setup / train / eval entry points
└── configs/  docs/  tests/  services/  tools/
```

Datasets, weights, checkpoints and run outputs are **not** in this repository.
They are created at runtime under `$GTL_ROOT` and `$GTL_CHECKPOINT_ROOT` — see
[docs/deployment.md](docs/deployment.md).

## Methods

| Method | Trainer | Teacher | Teacher weight |
| --- | --- | :---: | --- |
| **`global-2`** | `main_sod` | yes | **ours** — gated on the measured outcome gap, irreversible handoff |
| `grpo_opd` | `main_sod` | yes | fixed (the "pure OPD" rows) |
| `sod` | `main_sod` | yes | adapted per turn to measured disagreement |
| `atod` | `main_atod` | yes | annealed on a fixed 80-step schedule + T-DUR |
| `grpo` | `main_ppo` | no | — (baseline and teacher training) |
| `prompt_only` | `main_ppo` | no | — (evaluation only, not trainable) |

That is the whole registry (`python -m gtl_runner.cli methods`). The baselines
differ only in *how the teacher weight is set*, which is the axis the paper
compares. Each identity — KL handling, coefficients, schedule — is declared in
[gtl_runner/methods.py](gtl_runner/methods.py); the CLI never rewrites it
silently. `grpo` carries `algorithm.zero_variance_advantage=true`: a group whose
reward std collapses gets advantage 0 instead of `−penalty/1e-6` ≈ −1e5. The
divide-by-std formula is untouched otherwise, so it is GRPO, not Dr.GRPO
([rationale](docs/method_provenance.md)).

## Installation

Verified stack: Python 3.12 / PyTorch 2.8.0 (CUDA 12.8) / vLLM 0.11.0 /
FlashAttention 2.8.3.post1 / Ray 2.50.0 / Transformers 4.57.3.

```bash
export GTL_ROOT=/path/to/guide-then-let-go
cd "$GTL_ROOT"
source scripts/gtl_env.sh        # persistent paths + per-dataset conda env variables

scripts/gtl/build_env.sh gtl     # build an environment from scratch
scripts/gtl/setup_envs.sh all    # read-only dependency/asset check; INSTALL=1 to install

python -m pytest tests -q        # CPU-only regression tests (~20s), no GPU or assets
```

`setup.py` is the authority for runtime dependencies. **Launch scripts must
`source scripts/gtl_env.sh`**, or the checkpoint root silently falls back to
`$GTL_ROOT/checkpoints`; the CLI prints `[paths] checkpoint root: ...` at startup
— check that line first. Pitfalls: [docs/deployment.md](docs/deployment.md).

## Datasets

Assets live under `$GTL_ROOT/data/`, validated by
`scripts/gtl/setup_envs.sh <dataset>`.

**ALFWorld** — `pip install alfworld==0.4.2 gymnasium==0.29.1
stable-baselines3==2.6.0`, then `alfworld-download -f`. Assets are
`data/alfworld/{json_2.1.1,logic,detectors}/`, exported as `ALFWORLD_DATA`. The
oracle/text controller is used, so no visual reasoning is involved. Splits: one
training set plus `eval_in_distribution` / `eval_out_of_distribution` (the
official `valid_seen` / `valid_unseen`).

**WebShop** — follow upstream [WebShop](https://github.com/princeton-nlp/WebShop)
for `data/webshop/{items_shuffle_1000.json,items_ins_v2_1000.json,items_human_ins.json}`
and a prebuilt Lucene index at `search_engine/indexes_1k/`. Search runs
**in-process** in each Ray worker via Lucene — no separate service. Requires
OpenJDK 21 (`JAVA_HOME` set by `gtl_env.sh`). The Lucene/pyserini version must
match the one the index was built with; `WEBSHOP_SEARCH_ENGINE` switches index
directories.

**ScienceWorld** — `pip install scienceworld==1.2.3`; the wheel bundles
`scienceworld.jar`, so nothing needs downloading or compiling. Each env worker
starts its own JVM via py4j. Splits are generated from the jar, not checked in:

```bash
scripts/gtl/setup_envs.sh sciworld            # validate wheel / jar / JDK / variations
python agent_system/environments/env_package/sciworld/gen_variations_idx.py   # regenerate
python scripts/gtl/download_rlvmr_index.py    # optional: RLVMR-comparable index ordering
```

| `--splits` | train | test | meaning |
| --- | ---: | ---: | --- |
| `seen` | 3322 | 1661 | seen tasks, held-out variations (the jar's **dev** split) |
| `unseen` | 3322 | 1684 | seen tasks, unseen variations (the jar's **test** split) |

Both share one training set. `seen`/`unseen` are ScienceWorld's own dev/test
splits (29 tasks, excluding `use-thermometer`), not splits we constructed.
`simplifications_preset=easy` is fixed throughout — scores under different
presets are not comparable.

> The environment wrapper is our own implementation on Ray actors; the
> experimental *protocol* (task set, splits, step limits, reward) follows RLVMR
> so the baselines are comparable to its Table 1. The success criterion is
> tightened to *real* completion (`getCompleted() and score >= 100 and not
> truncated`); RLVMR's original criterion is still recorded as
> `rlvmr_success_rate`. **No RLVMR file is redistributed here** — the variation
> index is generated from the jar, and their index ordering is opt-in via
> `download_rlvmr_index.py`, which verifies sha256. Details:
> [evaluation_protocols.md](docs/evaluation_protocols.md),
> [env_package/SOURCE.md](agent_system/environments/env_package/SOURCE.md).

<details>
<summary><b>Search-QA (not a main environment; code retained)</b></summary>

No available teacher is stronger than the student, so the gate collapses to zero
within a few steps and the method degrades to plain GRPO. It serves only as a
safety/degeneracy check and cannot support a distillation-gain claim.

A vendored SkyRL-Gym subset plus the Search-R1 parquet schema and an E5/FAISS
retriever. Runtime assets are not checked in; sources and immutable Hub revisions
are in `scripts/gtl/assets_search.json`:

```bash
python scripts/gtl/download_search_assets.py --root "$GTL_ROOT"
python scripts/gtl/download_models.py --root "$GTL_ROOT" --model all
```

Retriever: `intfloat/e5-base-v2` + `e5_Flat.index` + `wiki-18.jsonl`, top-k 3,
`SEARCH_URL` defaulting to `http://127.0.0.1:8000/retrieve`. Both training and
evaluation must be wrapped in `scripts/gtl/with_search_retriever.sh`, which
starts a scoped retriever, waits for its health check, execs the managed command,
then tears down only the retriever it started.

</details>

## Evaluation

Evaluation accepts **merged HF checkpoints only** and does not require a training
run first — pointing it at a base model with `--method prompt_only` is a valid
way to check the pipeline end to end. Protocol definitions:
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

Merge first, then evaluate (merging is skipped if `hf_merged` exists):

```bash
cd "$GTL_ROOT" && source scripts/gtl_env.sh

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
# ScienceWorld: eval_sciworld.sh --env-seeds 0 --rollout-seeds 0,1,2   # splits default to seen,unseen
```

Drop `--execute` for a dry run that prints the fully resolved command.
`--student` must point at the merged directory, not the base model: the student
segment of the `evaluations/` path is derived from `basename(--student)`.

Each cell writes its own manifest, log, status, trajectories and `metrics.json`.
After all cells run the CLI writes `summary.json` (expected / completed / failed
cells, checkpoint identity, primary metric, mean, sample SD, SEM) and
`per_cell.tsv` (one row per `(split, env_seed, rollout_seed)`). Failed cells stay
explicit in the summary and do not block the remaining cells.

## Training

Without `--execute` the CLI dry-runs and prints the resolved trainer command —
run that first. Non-empty checkpoint directories are protected by default;
`--resume` continues from the newest valid checkpoint. Extra Hydra overrides may
be appended after the CLI options (use `++` for keys the CLI already sets).

### 1. Train a teacher

A teacher is a smaller model trained with GRPO under the same protocol, merged to
HF format. Do this first — the student run needs both the merged checkpoint and
the `p_T` measured from this run. A teacher is per-environment: an ALFWorld
teacher is not a WebShop teacher even at the same size.

```bash
scripts/gtl/train_alfworld.sh --method grpo \
  --student /path/to/models/qwen2.5-1.5b-instruct \
  --seed 0 --gpus 8 --group-size 8 --train-size 16 --val-size 128 \
  --epochs 150 --wandb offline --execute

CK=${GTL_CHECKPOINT_ROOT}/alfworld/grpo/qwen2.5-1.5b-instruct/teacher-none/<run-id>/global_step_150/actor
./conda-envs/alfworld/bin/python scripts/model_merger.py merge \
  --backend fsdp --local_dir "$CK" --target_dir "$CK/hf_merged"
```

### 2. Measure `p_T`

`p_T` is a **measurement, not a tuning knob**: the mean `episode/success_rate`
over the last five training steps (146–150) of the teacher's own GRPO run — the
same metric the controller consumes on the student side, otherwise the gate's
zero point is undefined. It is **not** an OOD eval-panel number.

```bash
python scripts/gtl/teacher_score.py "$WANDB_DIR"/offline-run-<...>   # exact
python scripts/gtl/teacher_score.py "$GTL_LOG_ROOT"/<...>/run.log    # 3 decimals
# episode/success_rate over steps 146-150: 0.75, 0.805, 0.602, 0.727, 0.734
# teacher_score (p_T) = 0.7236
```

Then either **register it** in
[gtl_runner/teacher_scores.py](gtl_runner/teacher_scores.py) — preferred: it
records provenance alongside the value and the CLI injects it automatically,
keyed on (dataset, teacher path) matched against a *path segment* rather than the
basename — or **override it once** with `++algorithm.gtl.teacher_score=<value>`
appended to a train command, which suppresses auto-injection.

> ⚠️ **An unregistered teacher is a hard error, not a silent default.** `p_T`
> sets both the annealing zero point **and** the handoff trigger, so a wrong
> value does not merely under-dose the KD term — it hands off permanently early.

### 3. Train a student

The wrappers take identical arguments; only the teacher path differs per dataset.
`--allow-external-assets` is required when the teacher or student lives outside
the repository.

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

To switch baselines, change `--method` only (and drop `--teacher` for `grpo`);
everything else stays fixed. `train.parquet` holds 16 rows ⇒ `len(dataloader)=1`
⇒ `--epochs 150` is exactly 150 optimizer steps.

Once a run is up, confirm the schedule is live in
`logs/*/_step_metrics/<run>.jsonl`: `gtl/q_applied` (1.0 at step 1, then
monotonically decreasing), `gtl/p_student`, `gtl/handed_off`, and
`timing_s/teacher_forward` (drops to ~0 after handoff).

> **ScienceWorld.** The bottleneck is CPU/JVM, not GPU: each env worker owns a
> py4j JVM and there are `train_size × group_size + val_size` of them (257 at
> bs16), so after launching watch `pgrep -fc scienceworld` climb rather than the
> log. The budget is a fixed 150 steps, not a fixed sample count, so enlarging
> the batch only makes it slower. Out of memory: adjust
> `tensor_model_parallel_size` and `ppo_micro_batch_size_per_gpu` (neither changes
> the gradient math); do **not** touch `train_batch_size`, `ppo_mini_batch_size`,
> `group_size` or the length limits.

## Output layout

```text
${GTL_ROOT}/
├── data/  models/  wandb/  cache/  conda-envs/
├── logs/<id>/{run.log, RUN_ARGV.txt}
├── trajectories/<id>/
└── evaluations/<id>/{env-<e>/rollout-<r>/<split>/, summary.json, per_cell.tsv}

${GTL_CHECKPOINT_ROOT}/<id>/global_step_<n>/actor/

<id> = <dataset>/<method>/<student>/teacher-<teacher>/<run-id>
```

Checkpoints, logs and trajectories from one invocation share a timestamped
`run_id` (`train-YYYYMMDDTHHMMSSZ-s<seed>-<host>`, or set `--run-id`). An
existing non-empty `run_id` is refused by default; continuing requires both
`--run-id` and `--resume`. `grep '^step:' run.log` gives the per-step curve.

> ⚠️ **Do not judge how far an interrupted run got from `run.log` alone** —
> subprocess stdout is block-buffered, so per-step metrics can be lost entirely
> on SIGTERM. Recovery: [docs/gtl_runtime.md](docs/gtl_runtime.md).

## Weights & Biases

The entity is read from `WANDB_ENTITY` (we keep it in an untracked
`.secrets/wandb.env`, loaded by `gtl_env.sh` if present). Managed runs write only
to the project determined by [gtl_runner/profiles.py](gtl_runner/profiles.py),
pinned by `test_canonical_wandb_projects_are_pinned`:

| Dataset | Training | Evaluation |
| --- | --- | --- |
| ALFWorld | `opd2_alfworld` | `opd2_alfworld_eval` |
| WebShop | `opd2_webshop` | `opd2_webshop_eval` |
| ScienceWorld | `opd2_sciworld` | `opd2_sciworld_eval` |

They are separated because one managed evaluation expands into many single-step
runs, which would drown the training curves. (Search-QA: `opd2_search` /
`opd2_search_eval`.)

> ⚠️ **`wandb sync -p <project>` overrides the `trainer.project_name` a run
> declared for itself.** Do not add `-p` casually when syncing by hand.

## Documentation

- [gtl_runtime.md](docs/gtl_runtime.md) — runtime contract: seeds, teacher
  vocabulary compatibility, loss masking, JVM limits, W&B fallback, log buffering.
- [method_provenance.md](docs/method_provenance.md) — origin and identity of each method.
- [evaluation_protocols.md](docs/evaluation_protocols.md) — protocols and seed grids.
- [deployment.md](docs/deployment.md) — environment-variable reference.
- [project_layout.md](docs/project_layout.md) — directory responsibilities.
- [env_package/SOURCE.md](agent_system/environments/env_package/SOURCE.md) —
  upstream origin of the environment packages.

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
[WebShop](https://github.com/princeton-nlp/WebShop),
[SkillRL](https://github.com/aiming-lab/SkillRL) and
[Search-R1](https://github.com/PeterGriffinJin/Search-R1).

The ScienceWorld environment is based on
[ScienceWorld](https://github.com/allenai/ScienceWorld) (Apache-2.0, © 2022
Cognitive AI Lab + Allen Institute for AI;
[arXiv:2203.07540](https://arxiv.org/abs/2203.07540)). Its agentic-RL wrapper and
splits come from
[RLVMR](https://github.com/Tencent/DigitalHuman/tree/main/RLVMR) (Tencent;
[arXiv:2507.22844](https://arxiv.org/abs/2507.22844)), rewritten here into
verl-agent's Ray actor pattern — that wrapper does **not** come from verl-agent,
whose `env_package` contains no `sciworld`.

Released under the Apache License 2.0 ([LICENSE](LICENSE),
[Notice.txt](Notice.txt)), the license of the veRL code this repository derives
from.
