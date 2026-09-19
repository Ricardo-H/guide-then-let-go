# Project Layout

Which directory is responsible for what, and which parts are supported versus
inherited from upstream. The checkout doubles as the runtime root: source
packages and git-ignored runtime assets are siblings under one directory.

## Top-level structure

```text
<project-root>/
├── gtl_runner/          # Managed train/eval CLI -- the supported entry point
├── verl/                 # veRL-based trainers, workers, Hydra configuration
├── agent_system/         # Multi-turn rollout loop and the four task environments
├── gigpo/                # GiGPO core (verl-agent)
├── services/             # Long-running services (Search-QA retrieval server)
├── tools/                # Data-preprocessing utilities
├── configs/              # Skill documents + public environment dependency specs
├── scripts/              # Environment script and managed train/eval wrappers
├── tests/                # Managed-runtime and trainer regression tests
├── docs/                 # This documentation
├── pyproject.toml        # Build config (distribution name: gtl)
├── setup.py              # Dependency authority for the managed runtime
├── requirements*.txt     # Dependency pins
├── LICENSE               # Apache 2.0
├── Notice.txt            # Attribution and third-party inventory
└── README.md
```

Runtime directories (`data/`, `models/`, `checkpoints/`, `logs/`,
`trajectories/`, `evaluations/`, `conda-envs/`, `cache/`, `wandb/`) are created
under the same root by the managed wrappers and are git-ignored. Every one of
them is relocatable with an environment variable; see `deployment.md`.

## Managed runtime (supported)

- `gtl_runner/` — a command builder, not a trainer.
  - `cli.py` — argument parsing, path resolution, command construction,
    manifest writing, and evaluation aggregation (`summary.json`,
    `per_cell.tsv`). Every run gets a timestamped `run_id`, so checkpoints,
    logs, trajectories, and evaluations never overwrite a previous run;
    `--run-id` with `--resume` reattaches to an existing one.
  - `methods.py` — the canonical method registry: method ID → trainer module,
    teacher requirement, Hydra overrides. `python -m gtl_runner.cli methods`
    lists them; `method_provenance.md` explains their lineage.
  - `teacher_scores.py` — measured p_T per (dataset, teacher), with provenance.
  - `profiles.py`, `paths.py`, `assets.py` — per-dataset profiles, path
    resolution, asset preflight.
- `scripts/gtl_env.sh` — the single environment script. Defines the runtime
  roots (data, models, checkpoints, evaluations, trajectories, logs, caches,
  Java, W&B) and the per-dataset Conda environment variables (`ALFWORLD_ENV`,
  `WEBSHOP_ENV`, `SCIWORLD_ENV`, `SEARCH_TRAIN_ENV`, `SEARCH_RETRIEVER_ENV`,
  `GEMMA4_ENV`). Every value is overridable; `deployment.md` is the reference.

  `GTL_ENV` is an **alias** for `ALFWORLD_ENV` and `GTL_WEBSHOP_ENV` an alias
  for `WEBSHOP_ENV` — not separate environments. ALFWorld's rollout and trainer
  both run inside the environment carrying `alfworld==0.4.2`; pointing
  `GTL_ENV` at one without it makes training fail in `make_envs()` with
  `ModuleNotFoundError: No module named 'alfworld'`.
- `scripts/gtl/` — the managed entry points:
  - `build_env.sh`, `setup_envs.sh`, `setup_search.sh` — build the Conda
    environments and run read-only dependency/asset checks.
  - `download_models.py`, `download_search_assets.py` — fetch models and the
    Search-QA corpus/index.
  - `train_{alfworld,webshop,sciworld,search}.sh` — training wrappers.
  - `eval_{alfworld,webshop,sciworld,search}.sh`, `eval_after_train.sh` —
    evaluation wrappers. `eval_after_train.sh` merges the FSDP checkpoint to HF
    format via `scripts/model_merger.py` first.
  - `teacher_score.py` — measure a teacher's p_T from its own training run.
  - `with_search_retriever.sh` — wraps a Search-QA command with the retrieval
    server lifecycle (server code in `services/search_retriever/`).

## Trainers and workers

- `verl/trainer/`
  - `main_ppo.py` — GRPO and checkpoint evaluation (`prompt_only`, `grpo`).
  - `main_sod.py` — the OPD family: `grpo_opd`, `sod`, and `global-2`.
  - `main_atod.py` — the ATOD baseline trainer (fixed-time coefficient
    annealing + T-DUR).
  - `ppo/` — the Ray trainer implementations (`ray_trainer.py` →
    `rlsd_ray_trainer.py` → `sod_ray_trainer.py` → `atod_ray_trainer.py`), plus
    `ppo/gtl_gated_soft.py` (the gate schedule and the weighted reverse-KL
    loss).
  - `config/` — Hydra default configs.
- `verl/workers/` — actor, rollout, and other workers. `rollout/` carries its
  provenance in `verl/workers/rollout/SOURCE.md`.
- `verl/single_controller/` — single-controller orchestration.

Every registered method routes through one of three trainer modules
(`main_ppo.py`, `main_sod.py`, `main_atod.py`); ablation-only trainers and
method IDs are not part of this release.

## Agent system and environments

- `agent_system/multi_turn_rollout/` — the multi-turn rollout loop.
- `agent_system/environments/` — environment manager and packages.
  - `env_package/SOURCE.md` — provenance for every vendored environment.
  - `env_package/alfworld/` — vendored ALFWorld integration (see its `LICENSE`).
  - `env_package/webshop/` — vendored WebShop integration (see
    `webshop/webshop/LICENSE.md`).
  - `env_package/sciworld/` — ScienceWorld wrapper; the simulator itself is the
    published `scienceworld` wheel.
  - `env_package/search/` — Search-QA integration plus the vendored SkyRL-Gym
    subset under `search/third_party/skyrl_gym/`.
- `agent_system/memory/`, `agent_system/reward_manager/` — supporting modules.

> Search-QA is integrated and runtime-smoke verified (real retrieval, one-step
> GPU GRPO, checkpoint save/merge/load), but is not one of the main results.
> See `evaluation_protocols.md`.

## Skills and environment specs

`configs/skills/<task>/` holds the skill documents injected into the agent
prompt. `skill_mapping.json` is the authority in each directory: it lists the
skill files and the task→skill routing, and `SkillProvider` is constructed
unconditionally, so that file must exist for every task.
`configs/environments/` records public, reproducible dependency specs.

## Tests

`tests/` contains this project's regression tests only (`tests/trainer/`); the
inherited veRL test suites, which require multi-GPU and CI infrastructure, are
not part of this release. The tests cover the
runner's command construction, the gate schedule and its handoff latch,
multi-turn advantage, vocabulary compatibility for external teachers, tracking
fallback, and trajectory dumping.

## Documentation

- `deployment.md` — environment-variable reference and portable setup.
- `gtl_runtime.md` — runtime contract: seeds, logging, recovery.
- `method_provenance.md` — algorithm/trainer provenance and the method registry.
- `evaluation_protocols.md` — canonical profiles and evaluation protocols.
- `project_layout.md` — this file.

## Packaging notes

- The distribution is named `gtl` in both `pyproject.toml` and `setup.py`; the
  imported packages remain `verl`, `agent_system`, `gigpo`, and `gtl_runner`.
  `setup.py` is the dependency authority for the managed runtime.
- The version is read from `verl/version/version`.
