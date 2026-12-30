# Guide, Then Let Go

**Gap-Adaptive Teacher Scheduling (GATS) for sparse-reward agentic RL.**

Implementation of **GATS**; paper under review. This loss-space revision follows the current manuscript objective. The originally reported runs have not been rerun with this revision.
Environments: **ALFWorld**, **WebShop**, **ScienceWorld**.

This file covers how to run the code. Training and evaluation protocols,
hyperparameters and results are in the paper's appendix.

---

## Method

GRPO runs for the whole budget. A teacher adds a KD term whose weight tracks
the student's *current capability* relative to the teacher, and is dropped for
good once the student catches up.

```
before handoff:  L_t = L_GRPO + λ_t · L_OPD
after handoff:   L_t = L_GRPO

λ_t = max(1 − M_{S,t} / M_T, 0)
```

- `L_OPD = -mean(rho * (log pi_T - log pi_theta))` uses the importance ratio from the current and rollout student policies, with a mean over trajectories and valid tokens within each trajectory. The teacher is frozen. This auxiliary loss is added separately to GRPO.
- `M_T` — the teacher's reference performance (mean success rate over its last K training steps).
- `M_{S,t}` — the student's trailing-K success rate at step t.
- `λ_t` — the capability gap weight. It is measured, not scheduled: nothing about the
  teacher's weight depends on the step count.
- The first time `M_{S,t} ≥ M_T` the handoff **latches irreversibly** and the
  teacher forward pass is skipped for the rest of training.

Controller [gtl_gated_soft.py](verl/trainer/ppo/gtl_gated_soft.py) →
[sod_ray_trainer.py](verl/trainer/ppo/sod_ray_trainer.py); KD loss in
[dp_actor.py](verl/workers/actor/dp_actor.py). Config namespace `algorithm.gtl.*`.

| `--method` | Teacher | Teacher weight |
| --- | :---: | --- |
| **`gats`** | yes | measured capability gap, irreversible handoff — **this paper** |
| `grpo` | — | baseline, and how teachers are trained |
| `grpo_opd` | yes | fixed |
| `sod` | yes | per-turn, from measured disagreement |
| `atod` | yes | fixed 80-step anneal, plus T-DUR |
| `prompt_only` | — | evaluation only |

Each row's exact configuration is in [gtl_runner/methods.py](gtl_runner/methods.py);
per-dataset parameters are in [gtl_runner/profiles.py](gtl_runner/profiles.py).

---

## Quick start

```bash
export GTL_ROOT=/path/to/guide-then-let-go
cd "$GTL_ROOT" && source scripts/gtl_env.sh
PY=./conda-envs/alfworld/bin/python

# 1. environments, then each dataset's Python dependencies
scripts/gtl/build_env.sh gtl                    # trainer, ALFWorld, ScienceWorld
scripts/gtl/build_env.sh webshop                # WebShop
INSTALL=1 scripts/gtl/setup_envs.sh alfworld
INSTALL=1 scripts/gtl/setup_envs.sh sciworld    # needs a JDK -- see Setup

# 2. assets (see Datasets) and base models
./conda-envs/alfworld/bin/alfworld-download -f
$PY scripts/gtl/download_models.py --root "$GTL_ROOT" --model all

# 3. WebShop last: its assets are a manual download, and its check requires them
INSTALL=1 scripts/gtl/setup_envs.sh webshop

# 4. verify
scripts/gtl/setup_envs.sh all                   # every env imports, every asset present
$PY -m pytest tests -q                          # CPU only, no assets needed
```

`scripts/gtl_env.sh` defines every path the code uses and is the reference for
them; the train and eval launchers source it themselves. `$PY` below always
means `./conda-envs/alfworld/bin/python`.

---

## Setup

Python 3.12 and PyTorch 2.8 (CUDA 12.8). The exact pins are in
[requirements-qwen-cu128.txt](scripts/gtl/requirements-qwen-cu128.txt).

`build_env.sh` uses whichever of **micromamba**, **mamba** or **conda** it finds
— install any one of them ([Miniforge](https://github.com/conda-forge/miniforge)
is the usual choice). There are two environments, because WebShop pins numpy
1.26 / gym 0.24, which the trainer stack cannot satisfy at the same time:

| Environment | Used by |
| --- | --- |
| `conda-envs/alfworld` | trainer, ALFWorld, ScienceWorld |
| `conda-envs/webshop` | WebShop |

> **ScienceWorld needs a JDK.** `gtl_env.sh` finds OpenJDK 21 automatically in
> the standard system locations. If it is missing, install it first:
> `apt install openjdk-21-jdk` (Debian/Ubuntu) or
> `dnf install java-21-openjdk-devel` (RHEL/Fedora).

---

## Datasets

`scripts/gtl/setup_envs.sh <dataset>` installs that environment's Python
dependencies when given `INSTALL=1`, and always verifies that its assets are in
place. Assets go under `$GTL_ROOT/data/`.

| Dataset | Assets | Eval splits |
| --- | --- | --- |
| ALFWorld | `./conda-envs/alfworld/bin/alfworld-download -f` | `eval_in_distribution`, `eval_out_of_distribution` |
| WebShop | `$PY scripts/gtl/download_webshop_data.py` | `default` |
| ScienceWorld | already in the repository (`agent_system/environments/env_package/sciworld/variations_idx/`) | `seen`, `unseen`, `unseen_task` |

WebShop needs `items_shuffle_1000.json`, `items_ins_v2_1000.json` and
`items_human_ins.json` under `data/webshop/`, then the Lucene index its catalog
is searched through:

```bash
$PY scripts/gtl/download_webshop_data.py                             # -> data/webshop/
./conda-envs/webshop/bin/python scripts/gtl/build_webshop_index.py   # -> data/webshop/search_engine/indexes_1k/
```

The catalog comes from a mirror, verified against the sha256 of the copy every
number here was produced with — upstream WebShop distributes it through Google
Drive links that now return 404.

> **Build the index yourself rather than copying one in.** A Lucene index
> written by a different pyserini opens without error and then returns no hits,
> so every search comes back empty and the reward is a clean zero — which reads
> exactly like a method that does not work.

> **Evaluating ScienceWorld also needs RLVMR's variation index.** It is not
> redistributed here (upstream license is NOASSERTION), so fetch it once:
> `$PY scripts/gtl/download_rlvmr_index.py`. Training does not need it.

The trainer also expects a train/test parquet pair under `data/verl-agent/text/`.
The environments generate every prompt at rollout time, so these carry no task
content — one row is one episode slot, and the row counts bound `--train-size`
and `--val-size`. Write them once:

```bash
$PY scripts/gtl/make_agent_data.py          # 16 train / 128 test rows: covers every command below
```

Pass `--train-rows N` if you raise `--train-size` above 16.

---

## Models

```bash
$PY scripts/gtl/download_models.py --root "$GTL_ROOT" --model all
```

That fetches the base Qwen2.5-Instruct checkpoints (1.5B / 3B / 7B / 14B).
Previously released teacher and GATS student checkpoints are available on Hugging Face:

**[https://huggingface.co/collections/Ricardo-H/gtl](https://huggingface.co/collections/Ricardo-H/gtl)**

These checkpoints predate this code revision. Each repository name encodes the environment, teacher size, and student size
(e.g. `alfworld-global2-1p5b-to-7b`). Download with:

```bash
huggingface-cli download Ricardo-H/alfworld-global2-1p5b-to-7b \
  --local-dir models/alfworld-gats-1p5b-to-7b
```

---

## Training

Without `--execute` the CLI prints the resolved trainer command and stops — use
that to inspect a run before launching it.

**1. Teacher.** GRPO, one per environment.

```bash
scripts/gtl/train_alfworld.sh --method grpo \
  --student /path/to/qwen2.5-1.5b-instruct \
  --seed 0 --gpus 8 --group-size 8 --train-size 16 --val-size 128 \
  --epochs 150 --wandb offline --execute
```

**2. Measure `p_T`** — the teacher's mean `episode/success_rate` over its own
steps 146–150. Measure it once per teacher and pass it to every student run that
uses that teacher; `--method gats` refuses to start without it.

```bash
$PY scripts/gtl/teacher_score.py "$WANDB_DIR"/offline-run-<...>   # exact
$PY scripts/gtl/teacher_score.py "$GTL_LOG_ROOT"/<...>/run.log    # 3 decimals
```

**3. Student.**

```bash
scripts/gtl/train_alfworld.sh --method gats \
  --student /path/to/qwen2.5-7b-instruct \
  --teacher /path/to/alfworld-teacher --teacher-score <p_T> \
  --seed 0 --gpus 8 --group-size 8 --train-size 16 --val-size 128 \
  --epochs 150 --wandb offline --allow-external-assets --execute
```

`train_webshop.sh` and `train_sciworld.sh` take the same flags.
`--allow-external-assets` is required when a model lives outside the repository.

To switch baselines change `--method` and nothing else (drop `--teacher` for
`grpo`). Extra Hydra overrides go after the CLI options, with `++` for keys the
CLI already sets. The schedule is logged to `logs/_step_metrics/<run>.jsonl` as
`gtl/q_applied`, `gtl/p_student` and `gtl/handed_off`.

---

## Evaluation

Evaluation takes **merged HF checkpoints**. FSDP shards live under `actor/`:

```bash
$PY scripts/model_merger.py merge --backend fsdp \
  --local_dir  "<checkpoint>/global_step_<n>/actor" \
  --target_dir "<checkpoint>/global_step_<n>/hf_merged"
```

Then run `eval_alfworld.sh`, `eval_webshop.sh` or `eval_sciworld.sh`:

```bash
CK=<merged-hf-checkpoint>

scripts/gtl/eval_alfworld.sh --method gats \
  --student "$CK" --checkpoint "$CK" \
  --env-seeds 0 --rollout-seeds 0,1,2 \
  --splits eval_out_of_distribution,eval_in_distribution \
  --gpus 8 --wandb offline --execute
```

`eval_webshop.sh` and `eval_sciworld.sh` take the same flags. `--env-seeds` and
`--rollout-seeds` take comma-separated lists and are run as a grid; the seeds and
splits used in the paper are in its appendix.

ScienceWorld evaluation runs under RLVMR's protocol by default
([`RLVMR_EVAL_COMPAT`](gtl_runner/cli.py)), which reads their variation index —
run `download_rlvmr_index.py` first, as above.

To exercise the whole evaluation path before you have trained anything, point
`prompt_only` at a base model — it needs no teacher and no checkpoint of ours:

```bash
scripts/gtl/eval_alfworld.sh --method prompt_only \
  --student models/qwen2.5-1.5b-instruct --checkpoint models/qwen2.5-1.5b-instruct \
  --env-seeds 0 --rollout-seeds 0 --splits eval_out_of_distribution \
  --gpus 8 --wandb offline --execute
```

On 8×H100 that finishes in about ten minutes and writes a `summary.json` with
`val/success_rate` near 0.06 — the untrained baseline, and a cheap way to
confirm the environment, the rollout loop and the scoring all work.

---

## Outputs

```text
<id> = <dataset>/<method>/<student>/teacher-<teacher>/<run-id>

training    logs/<id>/{run.log,RUN_ARGV.txt,run_config.json}
            trajectories/<id>/
            ${GTL_CHECKPOINT_ROOT}/<id>/global_step_<n>/actor/

evaluation  evaluations/<id>/{summary.json,per_cell.tsv}
            evaluations/<id>/env-<e>/rollout-<r>/<split>/
                {run.log,metrics.json,run_status.json,trajectories/}
```

An evaluation keeps its own `run.log` beside the cell it belongs to, not under
`logs/`. `summary.json` aggregates the grid — `complete` says whether every
env-seed × rollout-seed × split cell finished, and each metric carries `mean`,
`sample_sd` and `sem` across cells; `per_cell.tsv` is the same numbers, one row
per cell.

Everything but checkpoints stays under `$GTL_ROOT`, where it is small and
greppable. Point `GTL_CHECKPOINT_ROOT` at a large filesystem for anything past 7B.

---

## Citation

```bibtex
@misc{gtl,
  title  = {Guide, Then Let Go: Gap-Adaptive Teacher Scheduling
            for Sparse-Reward Agentic RL},
  year   = {2026},
  note   = {Preprint. Citation to be updated.}
}
```

## Acknowledgements and license

Built on [SDAR](https://github.com/ZJU-REAL/SDAR),
[verl-agent](https://github.com/langfengQ/verl-agent),
[veRL](https://github.com/volcengine/verl),
[ALFWorld](https://github.com/alfworld/alfworld) and
[WebShop](https://github.com/princeton-nlp/WebShop). What was vendored from
where, and what was changed, is recorded in
[env_package/SOURCE.md](agent_system/environments/env_package/SOURCE.md).

The ScienceWorld environment is based on
[ScienceWorld](https://github.com/allenai/ScienceWorld) (Apache-2.0, © 2022
Cognitive AI Lab + Allen Institute for AI;
[arXiv:2203.07540](https://arxiv.org/abs/2203.07540)). Its agentic-RL protocol
and splits follow [RLVMR](https://github.com/Tencent/DigitalHuman/tree/main/RLVMR)
(Tencent; [arXiv:2507.22844](https://arxiv.org/abs/2507.22844)), rewritten here
onto verl-agent's Ray actor pattern. No RLVMR file is redistributed.

Released under the Apache License 2.0 ([LICENSE](LICENSE),
[Notice.txt](Notice.txt)).
