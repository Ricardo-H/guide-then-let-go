# Guide, Then Let Go

Outcome-gap annealed on-policy distillation for sparse-reward agentic RL.
Official implementation; paper TBD. Environments: ALFWorld, WebShop, ScienceWorld.

This file covers how to run the code. Training and evaluation protocols,
hyperparameters and results are in the paper's appendix.

## Method

GRPO runs for the whole budget. The teacher adds a KD term whose weight is the
outcome gap, and is dropped for good once the student catches up:

```
before handoff:  L_t = L_GRPO + λ_max · q_t · L_OPD
after handoff:   L_t = L_GRPO

q_t = max(1 − p_{S,t} / p_T, 0)
```

`L_OPD` is a reverse KL (k3) against an external teacher, teacher log-probs
detached. `p_T` is the teacher's measured training success rate; `p_{S,t}` is the
student's over a trailing five-step window. The first time `p_{S,t} ≥ p_T` the
handoff latches irreversibly and the teacher forward pass is skipped.

Controller [gtl_gated_soft.py](verl/trainer/ppo/gtl_gated_soft.py) →
[sod_ray_trainer.py](verl/trainer/ppo/sod_ray_trainer.py); KD loss in
[dp_actor.py](verl/workers/actor/dp_actor.py). Config namespace `algorithm.gtl.*`.

| `--method` | Trainer | Teacher | Teacher weight |
| --- | --- | :---: | --- |
| `global-2` | `main_sod` | yes | outcome-gap gate, irreversible handoff (this paper) |
| `grpo_opd` | `main_sod` | yes | fixed |
| `sod` | `main_sod` | yes | per-turn, from measured disagreement |
| `atod` | `main_atod` | yes | fixed 80-step anneal, plus T-DUR |
| `grpo` | `main_ppo` | no | baseline, and how teachers are trained |
| `prompt_only` | `main_ppo` | no | evaluation only |

Each row's exact configuration is in [gtl_runner/methods.py](gtl_runner/methods.py);
per-dataset parameters are in [gtl_runner/profiles.py](gtl_runner/profiles.py).

## Setup

Python 3.12, PyTorch 2.8.0 (cu128), vLLM 0.11.0, FlashAttention 2.8.3.post1,
Ray 2.50.0, Transformers 4.57.3.

`build_env.sh` creates the conda environments. It uses **micromamba** if
available (fastest), and falls back to `mamba` or `conda` automatically. Any
of the three works; install whichever you prefer:

```bash
# micromamba (recommended — fast, no base env needed)
"${SHELL}" <(curl -L micro.mamba.pm/install.sh)   # then open a new shell

# or: conda / mamba via Miniforge
# https://github.com/conda-forge/miniforge
```

Then build the environments:

```bash
export GTL_ROOT=/path/to/guide-then-let-go
cd "$GTL_ROOT"
source scripts/gtl_env.sh

scripts/gtl/build_env.sh gtl       # trainer env; ALFWorld and ScienceWorld share it
scripts/gtl/build_env.sh webshop   # WebShop needs its own: conflicting pins

./conda-envs/alfworld/bin/python -m pytest tests -q   # CPU only, no assets needed
```

`scripts/gtl_env.sh` defines every path the code uses and is the reference for
them; the train and eval launchers source it themselves.

**ScienceWorld requires a JDK.** `gtl_env.sh` first looks for a bundled JDK at
`$GTL_ROOT/java/jdk/java-21-openjdk-amd64`, then checks the standard system
locations automatically. If Java is not found, install OpenJDK 21 before
running the ScienceWorld setup step:

```bash
# Debian / Ubuntu
sudo apt install openjdk-21-jdk

# RHEL / CentOS / Fedora
sudo dnf install java-21-openjdk-devel
```

## Datasets

`INSTALL=1 scripts/gtl/setup_envs.sh all` installs each environment's Python
dependencies and checks its assets. Without `INSTALL=1` it only checks. Assets
go under `$GTL_ROOT/data/`:

```bash
./conda-envs/alfworld/bin/alfworld-download -f
#   -> data/alfworld/{json_2.1.1,logic,detectors}

# WebShop: follow https://github.com/princeton-nlp/WebShop
#   -> data/webshop/{items_shuffle_1000.json,items_ins_v2_1000.json,items_human_ins.json}
#   -> data/webshop/search_engine/indexes_1k/   (prebuilt Lucene index, OpenJDK 21)

PY=./conda-envs/alfworld/bin/python
$PY agent_system/environments/env_package/sciworld/gen_variations_idx.py
$PY scripts/gtl/download_rlvmr_index.py        # optional: RLVMR index ordering
```

| Dataset | Splits |
| --- | --- |
| ALFWorld | `eval_in_distribution` / `eval_out_of_distribution` |
| WebShop | `default` |
| ScienceWorld | `seen` / `unseen` / `unseen_task` |

## Checkpoints

```bash
./conda-envs/alfworld/bin/python scripts/gtl/download_models.py --root "$GTL_ROOT" --model all
```

That fetches the base models. Trained teachers and students are withheld during
review; train a teacher with step 1 below and measure its `p_T`, and the student
runs need nothing else.

## Training

Without `--execute` the CLI prints the resolved trainer command and stops.

1. Teacher: GRPO, one per environment, merged to HF afterwards.

```bash
scripts/gtl/train_alfworld.sh --method grpo \
  --student /path/to/qwen2.5-1.5b-instruct \
  --seed 0 --gpus 8 --group-size 8 --train-size 16 --val-size 128 \
  --epochs 150 --wandb offline --execute
```

2. `p_T`: the teacher's mean `episode/success_rate` over its own steps 146–150.
   Measure it once per teacher and pass it to every student run that uses that
   teacher; `--method global-2` refuses to start without it.

```bash
PY=./conda-envs/alfworld/bin/python
$PY scripts/gtl/teacher_score.py "$WANDB_DIR"/offline-run-<...>   # exact
$PY scripts/gtl/teacher_score.py "$GTL_LOG_ROOT"/<...>/run.log    # 3 decimals
```

3. Student. `--allow-external-assets` is required when a model lives outside the
   repository.

```bash
scripts/gtl/train_alfworld.sh --method global-2 \
  --student /path/to/qwen2.5-7b-instruct \
  --teacher /path/to/alfworld-teacher --teacher-score <p_T> \
  --seed 0 --gpus 8 --group-size 8 --train-size 16 --val-size 128 \
  --epochs 150 --wandb offline --allow-external-assets --execute

# train_webshop.sh and train_sciworld.sh take the same flags
```

To switch baselines change `--method` and nothing else (drop `--teacher` for
`grpo`). Extra Hydra overrides go after the CLI options, with `++` for keys the
CLI already sets. The schedule is logged to `logs/_step_metrics/<run>.jsonl` as
`gtl/q_applied`, `gtl/p_student` and `gtl/handed_off`.

## Evaluation

Evaluation takes merged HF checkpoints. FSDP shards live under `actor/`:

```bash
./conda-envs/alfworld/bin/python scripts/model_merger.py merge \
  --backend fsdp \
  --local_dir "<checkpoint>/global_step_<n>/actor" \
  --target_dir "<checkpoint>/global_step_<n>/hf_merged"
```

Then run `scripts/gtl/eval_alfworld.sh`, `eval_webshop.sh` or `eval_sciworld.sh`:

```bash
cd "$GTL_ROOT" && source scripts/gtl_env.sh
CK=<merged-hf-checkpoint>

scripts/gtl/eval_alfworld.sh --method global-2 \
  --student "$CK" --checkpoint "$CK" \
  --env-seeds 0 --rollout-seeds 0,1,2 \
  --splits eval_out_of_distribution,eval_in_distribution \
  --gpus 8 --wandb offline --execute
```

`--env-seeds` and `--rollout-seeds` take comma-separated lists and are run as a
grid; the seeds and splits used in the paper are in its appendix.

## Output layout

```text
${GTL_ROOT}/logs/<id>/{run.log,RUN_ARGV.txt}    trajectories/<id>/
${GTL_ROOT}/evaluations/<id>/{env-<e>/rollout-<r>/<split>/,summary.json,per_cell.tsv}
${GTL_CHECKPOINT_ROOT}/<id>/global_step_<n>/actor/

<id> = <dataset>/<method>/<student>/teacher-<teacher>/<run-id>
```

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
