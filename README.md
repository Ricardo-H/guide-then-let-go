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
source scripts/gtl_env.sh          # required by every launcher

scripts/gtl/build_env.sh gtl       # trainer env (ALFWorld + ScienceWorld)
scripts/gtl/build_env.sh webshop   # WebShop env (separate: conflicting pins)
scripts/gtl/setup_envs.sh all      # dependency/asset check (INSTALL=1 to install)

python -m pytest tests -q          # CPU-only, no GPU or assets needed
```

Runtime variables: [docs/deployment.md](docs/deployment.md).

## Datasets

Assets go under `$GTL_ROOT/data/`.

```bash
# ALFWorld
pip install alfworld==0.4.2 gymnasium==0.29.1 stable-baselines3==2.6.0
alfworld-download -f                          # -> data/alfworld/{json_2.1.1,logic,detectors}

# WebShop: follow https://github.com/princeton-nlp/WebShop
#   -> data/webshop/{items_shuffle_1000.json,items_ins_v2_1000.json,items_human_ins.json}
#   -> data/webshop/search_engine/indexes_1k/   (prebuilt Lucene index, OpenJDK 21)

# ScienceWorld
pip install scienceworld==1.2.3
python agent_system/environments/env_package/sciworld/gen_variations_idx.py
python scripts/gtl/download_rlvmr_index.py    # optional: RLVMR index ordering
```

| Dataset | Splits |
| --- | --- |
| ALFWorld | `eval_in_distribution` / `eval_out_of_distribution` |
| WebShop | `default` |
| ScienceWorld | `seen` / `unseen` / `unseen_task` |

Protocols and success definitions:
[docs/evaluation_protocols.md](docs/evaluation_protocols.md).

## Checkpoints

Base models:

```bash
python scripts/gtl/download_models.py --root "$GTL_ROOT" --model all
```

Trained teachers and students are **withheld during review**. Train a teacher
yourself with step 1 of [Training](#training), then register its `p_T` — the
student runs need nothing else.

## Evaluation

Takes merged HF checkpoints only. Drop `--execute` for a dry run that prints the
resolved command.

```bash
cd "$GTL_ROOT" && source scripts/gtl_env.sh
CK=<merged-hf-checkpoint>

scripts/gtl/eval_alfworld.sh --method global-2 \
  --student "$CK" --checkpoint "$CK" \
  --env-seeds 0 --rollout-seeds 0,1,2 \
  --splits eval_out_of_distribution,eval_in_distribution \
  --gpus 8 --wandb offline --execute

scripts/gtl/eval_webshop.sh --method global-2 \
  --student "$CK" --checkpoint "$CK" \
  --env-seeds 0,1,2,3,4 --rollout-seeds 0 \
  --gpus 8 --wandb offline --execute

scripts/gtl/eval_sciworld.sh --method global-2 \
  --student "$CK" --checkpoint "$CK" \
  --env-seeds 0 --rollout-seeds 0,1,2 \
  --gpus 8 --wandb offline --execute
```

Merge a sharded FSDP checkpoint first — the shards live under `actor/`:

```bash
./conda-envs/alfworld/bin/python scripts/model_merger.py merge \
  --backend fsdp \
  --local_dir "<checkpoint>/global_step_<n>/actor" \
  --target_dir "<checkpoint>/global_step_<n>/hf_merged"
```

Each cell writes its own manifest, log, trajectories and `metrics.json`; the CLI
then writes `summary.json` and `per_cell.tsv`.

> ⚠️ ALFWorld and ScienceWorld sweep the rollout seed with `env.seed` pinned
> (**generation noise**); WebShop sweeps the env seed (**task noise**). The two
> error bars are not the same quantity.

## Training

Without `--execute` the CLI dry-runs and prints the resolved trainer command.

**1. Teacher** — GRPO, per environment, merged to HF afterwards.

```bash
scripts/gtl/train_alfworld.sh --method grpo \
  --student /path/to/qwen2.5-1.5b-instruct \
  --seed 0 --gpus 8 --group-size 8 --train-size 16 --val-size 128 \
  --epochs 150 --wandb offline --execute
```

**2. `p_T`** — the teacher's mean `episode/success_rate` over its own steps
146–150. An unregistered teacher is a hard error, not a silent default.

```bash
python scripts/gtl/teacher_score.py "$WANDB_DIR"/offline-run-<...>   # exact
python scripts/gtl/teacher_score.py "$GTL_LOG_ROOT"/<...>/run.log    # 3 decimals
```

Register it in [gtl_runner/teacher_scores.py](gtl_runner/teacher_scores.py), or
override once with `++algorithm.gtl.teacher_score=<value>`.

**3. Student** — `--allow-external-assets` is required when a model lives
outside the repository.

```bash
scripts/gtl/train_alfworld.sh --method global-2 \
  --student /path/to/qwen2.5-7b-instruct \
  --teacher /path/to/alfworld-teacher \
  --seed 0 --gpus 8 --group-size 8 --train-size 16 --val-size 128 \
  --epochs 150 --wandb offline --allow-external-assets --execute

# train_webshop.sh / train_sciworld.sh: same flags, per-environment teacher
```

To switch baselines change `--method` only (and drop `--teacher` for `grpo`).
Extra Hydra overrides go after the CLI options (`++` for keys the CLI sets).
The schedule is logged to `logs/_step_metrics/<run>.jsonl` as `gtl/q_applied`,
`gtl/p_student` and `gtl/handed_off`.

## Output layout

```text
${GTL_ROOT}/logs/<id>/{run.log,RUN_ARGV.txt}    trajectories/<id>/
${GTL_ROOT}/evaluations/<id>/{env-<e>/rollout-<r>/<split>/,summary.json,per_cell.tsv}
${GTL_CHECKPOINT_ROOT}/<id>/global_step_<n>/actor/

<id> = <dataset>/<method>/<student>/teacher-<teacher>/<run-id>
```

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
