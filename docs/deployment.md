# Deployment: Portable vs Site

This document explains how to run GTL on your own machine ("portable"
deployment) versus the preconfigured multi-node host the project was developed
on ("site" deployment). All paths in the managed runtime are overridable
through environment variables, so the only difference between the two is the
set of paths you point them at.

The repository can be used as both the source checkout and the persistent runtime root. The developed-on site anchored it at a single shared-filesystem directory, but no specific path is required — a portable install chooses its own root.

## The one environment variable that matters most

`scripts/gtl_env.sh` and `gtl_runner` both derive every other path from
`GTL_ROOT`:

```bash
export GTL_ROOT="${GTL_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"   # defaults to the checkout
```

Set `GTL_ROOT` to your own directory and almost everything else follows. The
managed CLI (`gtl_runner`) reads the same variable:

```python
GTL_ROOT = Path(os.environ.get("GTL_ROOT", Path.cwd())).resolve()
GTL_ROOT = Path(os.environ.get("GTL_ROOT", GTL_ROOT)).resolve()
```

The intended layout is a single repository root: source packages and ignored runtime assets are siblings, with no nested project checkout.

## Portable setup (your own machine)

```bash
# 1. Clone the repository at the root you want to use.
export GTL_ROOT="$HOME/guide-then-let-go"
git clone <repository-url> "$GTL_ROOT"
cd "$GTL_ROOT"
export GTL_ROOT="$GTL_ROOT"

# 2. Install the stack (see README "Installation"). Then source the env script.
source scripts/gtl_env.sh

# 3. Point ALFWorld/WebShop data and the JDK at your own copies.
#    (The script already derives these from GTL_ROOT, so they exist as
#     empty dirs after sourcing; you must populate them with real assets.)
#     - $ALFWORLD_DATA  <- alfworld-download -f output
#     - $WEBSHOP_DATA   <- upstream WebShop item files + Lucene index
#     - $JAVA_HOME      <- an OpenJDK 21 install

# 4. (Optional) pick your own student model.
export GTL_STUDENT_MODEL="$GTL_ROOT/models/qwen2.5-1.5b-instruct"

# 5. Dry-run, then execute via the managed wrappers.
scripts/gtl/train_alfworld.sh --method grpo --student "$GTL_STUDENT_MODEL" --gpus 8 --train-size 16
scripts/gtl/train_alfworld.sh --method grpo --student "$GTL_STUDENT_MODEL" --gpus 8 --train-size 16 --execute
```

Nothing in the portable setup references the site paths.

## Site setup (an already-provisioned host)

A provisioned host anchors everything at the checkout itself and keeps the
verified stack in `$GTL_ROOT/conda-envs/alfworld`. On such a host you simply:

```bash
cd /path/to/guide-then-let-go
source scripts/gtl_env.sh
```

`docs/gtl_runtime.md` describes that site layout in detail (data, models,
checkpoints, evaluations, trajectories, logs, caches, JDK, W&B). It is a
description of **that host**, not a requirement for running the project.

## Environment-variable reference

All variables are read with a fallback (`${VAR:-default}`). The "site default"
column is what you get on the configured host when the variable is unset; the
"portable override" column is what you set for your own machine. Defaults
come from `scripts/gtl_env.sh` (and `gtl_runner/cli.py` for `GTL_ROOT` /
`GTL_ROOT`).

| Variable | Site default | Purpose |
|---|---|---|
| `GTL_ROOT` | the checkout directory | Root of all durable runtime assets. |
| `GTL_ROOT` | `$GTL_ROOT` | Repository root (added to `PYTHONPATH`). |
| `GTL_ENV` | `$GTL_ROOT/conda-envs/alfworld` | Main Python 3.12 environment (ALFWorld/WebShop/trainer). |
| `GTL_WEBSHOP_ENV` | `$GTL_ENV` | WebShop environment (defaults to the trainer env; a separate Python 3.10 env is optional). |
| `GTL_DATA_ROOT` | `$GTL_ROOT/data` | Dataset root. |
| `ALFWORLD_DATA` | `$GTL_DATA_ROOT/alfworld` | ALFWorld PDDL/games/detectors. |
| `WEBSHOP_DATA` | `$GTL_DATA_ROOT/webshop` | WebShop item files + `search_engine/`. |
| `WEBSHOP_SEARCH_ENGINE` | `$WEBSHOP_DATA/search_engine` | Lucene index location. **Must match the reader's Lucene/pyserini version** — the main (`alfworld`) stack reads the Lucene 8 index under `search_engine/`. |
| `GTL_MODEL_ROOT` | `$GTL_ROOT/models` | Locally managed HF-format models. |
| `GTL_STUDENT_MODEL` | `$GTL_MODEL_ROOT/qwen2.5-1.5b-instruct` | Default portable student. Override with your own model. |
| `GTL_CHECKPOINT_ROOT` | `$GTL_ROOT/checkpoints` | Training checkpoints (`<dataset>/<method>/<student>/teacher-<teacher>/<run-id>`). The one output root you should expect to move off `$GTL_ROOT`: one 14B run at `save_freq=10` is ~2.5 TB, which will fill a shared filesystem. Read by `gtl_runner.cli`, so a launcher must `source scripts/gtl_env.sh` (or export this itself) or it silently falls back to `$GTL_ROOT/checkpoints`; `gtl_runner.cli train` prints the resolved root as `[paths] checkpoint root: ...`. If you move the root mid-project, existing checkpoints do **not** need migrating — they stay readable under `$GTL_ROOT/checkpoints` and `--resume` falls back there automatically when the configured root has nothing for that run-id. |
| `GTL_EVALUATION_ROOT` | `$GTL_ROOT/evaluations` | Evaluation manifests/logs/trajectories. |
| `GTL_TRAJECTORY_ROOT` | `$GTL_ROOT/trajectories` | Training trajectories. |
| `GTL_LOG_ROOT` | `$GTL_ROOT/logs` | Training logs. |
| `WANDB_DIR` | `$GTL_ROOT/wandb` | W&B local cache / offline runs. |
| `HF_HOME` | `$GTL_ROOT/cache/huggingface` | Hugging Face cache. |
| `PIP_CACHE_DIR` | `$GTL_ROOT/cache/pip` | pip cache. |
| `TORCH_EXTENSIONS_DIR` | `$GTL_ROOT/cache/torch_extensions` | Torch extension build cache. |
| `JAVA_HOME` | `$GTL_ROOT/java/jdk/java-21-openjdk-amd64` | OpenJDK 21 for WebShop Lucene. |
| `_JAVA_OPTIONS` | `-XX:+UseSerialGC -Xss512k -Xmx1g` | Bounded JVM heap/stack/serial GC. |
| `DATASETS_MAX_WORKERS` | `1` | Datasets worker cap. |
| `PYTHONPATH` | (prepends `$GTL_ROOT`) | Makes the repo importable. |

## Durable output layout (portable or site)

Regardless of root, the managed CLI organizes outputs the same way:

```text
$GTL_ROOT/
├── data/{alfworld,webshop,verl-agent/text}/
├── conda-envs/{alfworld,webshop}/
├── models/
├── checkpoints/<dataset>/<method>/<student>/teacher-<teacher>/seed-<seed>/
├── logs/<dataset>/<method>/<student>/teacher-<teacher>/seed-<seed>/
├── trajectories/<dataset>/<method>/<student>/teacher-<teacher>/seed-<seed>/
├── evaluations/<dataset>/<method>/<student>/teacher-<teacher>/<run-id>/
│   ├── env-<e>/rollout-<r>/<split>/
│   ├── summary.json
│   └── per_cell.tsv
├── wandb/
├── cache/{huggingface,pip,torch_extensions}/
└── java/jdk/...
```

`gtl_runner` places Hydra metadata under each managed log/evaluation
directory instead of an unmanaged `outputs/` tree. The small parquet files under
`data/verl-agent/text/` satisfy the dataloader schema; actual ALFWorld and
WebShop tasks are produced by environment rollouts.

## Secrets and tracking

- The environment script sources `$GTL_ROOT/.secrets/wandb.env` **only if it
  exists and is readable**, and never prints its contents. That file is
  git-ignored (`.gitignore` excludes `.secrets/`) and is **not** part of the
  release.
- W&B online mode is selected only when a key is present. If online
  initialization still fails, tracking retries once in offline mode under
  `$WANDB_DIR`. For a portable or offline setup, use `--wandb offline`.
- Example scripts in `examples/` use placeholder W&B keys such as
  `your_wandb_api_key_here`; replace them with your own key or run offline.

## Read-only dependency/asset checks

```bash
scripts/gtl/setup_envs.sh alfworld   # check ALFWorld package + config + data
scripts/gtl/setup_envs.sh webshop    # check WebShop imports + assets + index
scripts/gtl/setup_envs.sh sciworld   # check scienceworld wheel/jar/JDK/variations
scripts/gtl/setup_envs.sh all        # all three
```

Formal runs require every asset path to resolve inside `GTL_ROOT`. A portable
site that intentionally stores immutable assets elsewhere must opt in with
`GTL_ALLOW_EXTERNAL_ASSETS=1` or `--allow-external-assets`; the runner prints a
provenance warning. This opt-in is not used by the canonical paper runs.

These do **not** install packages by default. To install the declared
dependencies into the persistent environment:

```bash
INSTALL=1 scripts/gtl/setup_envs.sh all
```

## Installation note

`setup.py` is the package dependency authority for this runtime, together with
the pinned `scripts/gtl/requirements-*.txt` files that `build_env.sh` installs.
See README "Installation".
