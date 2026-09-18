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
| `WEBSHOP_SEARCH_ENGINE` | `$WEBSHOP_DATA/search_engine` | Lucene index location. **Must match the reader's Lucene/pyserini version** — the main (`alfworld`) stack reads the Lucene 8 index under `search_engine/`; the `gemma4` stack (pyserini 2.4.0 / Lucene 10) needs `search_engine_lucene10/`. |
| `SEARCH_QA_DATA` | `$GTL_DATA_ROOT/searchR1_processed_direct` | Search-R1 train/test parquet files. |
| `SEARCH_R1_DATA` | `$GTL_DATA_ROOT/searchR1` | Wikipedia corpus and E5 FAISS index. |
| `SEARCH_RETRIEVER_MODEL` | `$GTL_MODEL_ROOT/intfloat-e5-base-v2` | Local dense retriever encoder. |
| `SEARCH_RETRIEVER_INDEX` | `$SEARCH_R1_DATA/e5_Flat.index` | E5 FAISS index. |
| `SEARCH_RETRIEVER_CORPUS` | `$SEARCH_R1_DATA/wiki-18.jsonl` | Wikipedia retrieval corpus. |
| `SEARCH_RETRIEVER_ENV` | `$GTL_ROOT/conda-envs/search-retriever` | Isolated FAISS retriever environment. |
| `SEARCH_URL` | `http://127.0.0.1:8000/retrieve` | Single-query Search retriever endpoint. |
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
├── data/{alfworld,webshop,verl-agent/text,searchR1_processed_direct,searchR1}/
├── conda-envs/{alfworld,webshop,search-qa}/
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
scripts/gtl/setup_envs.sh search     # check portable Search source + assets/env
scripts/gtl/setup_envs.sh all        # all three
```

Search formal runs require these paths to resolve inside `GTL_ROOT`. A portable
site that intentionally stores immutable assets elsewhere must opt in with
`GTL_ALLOW_EXTERNAL_ASSETS=1` or `--allow-external-assets`; the runner prints a
provenance warning. This opt-in is not used by the canonical paper runs.

These do **not** install packages by default. To install the declared
dependencies into the persistent environment:

```bash
INSTALL=1 scripts/gtl/setup_envs.sh all
```

## Gemma4 env: bare `bin/python` launch quirks

The `gemma4` teacher/student stack (`conda-envs/search-qa/gemma4`, Python 3.12 /
torch 2.11.0+cu129 / vLLM 0.26.0 / flashinfer 0.6.14 / pyserini 2.4.0) is normally
run via `conda activate`, whose activation hooks inject the env `bin/` onto `PATH`
and the bundled `nvidia/*/lib` + `torch/lib` onto `LD_LIBRARY_PATH`. Launching with a
**bare `bin/python`** (e.g. a resume script that only sources `scripts/gtl_env.sh`)
skips those hooks and hits three failures. Fix all three before launch:

1. **`IndexFormatTooOldException` (WebShop worker init).** pyserini 2.4.0 uses
   Lucene 10; the old index `$WEBSHOP_DATA/search_engine/indexes_1k` is Lucene 8.
   Use the Lucene-10 rebuild:

   ```bash
   export WEBSHOP_SEARCH_ENGINE=$WEBSHOP_DATA/search_engine_lucene10
   ```

   (`gtl_env.sh` honors this variable; `use_small=true` selects `indexes_1k`
   underneath. To rebuild other indexes: `run_indexing.sh` under the webshop engine
   dir with `resources_1k/documents.jsonl`.)

2. **`ImportError: libcudart.so.13`.** vLLM 0.26.0's CUDA-13 stable-ABI extension
   `_C_stable_libtorch.abi3.so` needs `libcudart.so.13` and `libtorch.so` on the
   loader path; `gtl_env.sh` only adds system CUDA 12. Prepend the env-bundled dirs:

   ```bash
   GEMMA4=$GTL_ROOT/conda-envs/search-qa/gemma4
   export LD_LIBRARY_PATH="$GEMMA4/lib/python3.12/site-packages/nvidia/cu13/lib:$GEMMA4/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH"
   ```

3. **`FileNotFoundError: 'ninja'` (at `init_model`).** flashinfer JIT-compiles its
   sampling kernels at first vLLM rollout `init_model` (before `val_before_train`) by
   shelling out to `ninja` then `nvcc`. The env `bin/ninja` exists but isn't on `PATH`
   under bare python, and `nvcc` lives only at `/usr/local/cuda/bin`. Add both, and
   clear any half-built flashinfer cache (a dir with only `build.ninja` and no `.so`,
   which won't be retried otherwise):

   ```bash
   export CUDA_HOME=/usr/local/cuda
   export PATH="$GEMMA4/bin:$CUDA_HOME/bin:$PATH"
   # clear partial cache if present:
   #   rm -rf ~/.cache/flashinfer/<ver>/<arch>   # only if it lacks the .so
   ```

   The symptom appears in `run.log` as the `ninja` `FileNotFoundError` raised inside
   `ray::WorkerDict.actor_rollout_init_model()` / `TaskRunner.run()`.

Apply all three before launching the `gemma4` stack with a bare `bin/python`;
`conda activate` handles them for you.

## Installation note

`setup.py` is the package dependency authority for this runtime, together with
the pinned `scripts/gtl/requirements-*.txt` files that `build_env.sh` installs.
See README "Installation".
