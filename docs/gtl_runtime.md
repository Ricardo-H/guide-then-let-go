# GTL runtime layout

> This document describes the runtime layout on the **configured host** (the
> site deployment rooted at `${GTL_ROOT}`). Every path below is a
> default that can be overridden with environment variables for a portable
> deployment. See `deployment.md` for the variable reference and a portable
> setup walkthrough.

All durable runtime assets live under `${GTL_ROOT}`; pod-local `/root`, `/code`, and `/tmp` paths are not durable dependencies.

- `data/alfworld`: ALFWorld PDDL and game files (`ALFWORLD_DATA`)
- `data/webshop`: downloaded WebShop assets and Lucene index
- `data/verl-agent/text`: placeholder train/test parquet files used by the agent dataloader
- `models`: locally managed student and teacher HF-format models; `GTL_STUDENT_MODEL` defaults to `models/Llama-3.2-1B-Instruct` and may be overridden
- `checkpoints/<dataset>/<method>/<student>/teacher-<teacher>/seed-<seed>`: training checkpoints
- `evaluations/...`: evaluation manifests, logs, and trajectories
- `trajectories/...`: training trajectories
- `wandb`: online cache or offline runs
- `cache`: Hugging Face, pip, and torch extension caches
- `conda-envs/alfworld`: shared ALFWorld/training environment (`ALFWORLD_ENV`, built by `build_env.sh gtl`)
- `conda-envs/webshop`: WebShop rollout environment (`WEBSHOP_ENV`)
- `conda-envs/search-qa/{trainer,retriever,gemma4}`: Search-QA trainer, retrieval service, and the gemma4 profile

Load `scripts/gtl_env.sh` before using an upstream entry point. The four train/eval scripts in `scripts/gtl/` do this automatically and are the supported managed entry points; scripts under `examples/` remain upstream references. `scripts/gtl/setup_envs.sh` is a read-only import smoke by default; set `INSTALL=1` to install the declared dependencies into the persistent environments.

`gtl_runner` places Hydra metadata under each managed log/evaluation directory instead of an unmanaged `outputs/` tree. Formal ALFWorld and WebShop GRPO runs use all eight GPUs on one node with `RAY_ADDRESS=local` and are run in sequence rather than concurrently. Start each with the matching `scripts/gtl/train_*.sh` wrapper in a detached tmux session; `--resume` continues from the newest valid checkpoint, and runs start fresh otherwise.

Seed behavior follows ATOD's native environment implementation: `env.seed` initializes training environments and validation environments use `env.seed + 1000` inside `make_envs`. WebShop keeps an RNG stream and samples fresh goal indices on every reset, so repeating a seed does not mean every reset is the same exam. The unified eval CLI expands a canonical grid of three distinct axes, not a single seed list:

- `env_seed` seeds the environment workers (`env.seed`);
- `rollout_seed` seeds the rollout generation engine (`+actor_rollout_ref.rollout.seed`), and is only meaningful because validation samples (`val_kwargs.do_sample=true`);
- `split` selects the validation partition (`env.alfworld.eval_dataset`).

The canonical grid is `alfworld`: env 0 x rollout {0,1,2} x {eval_in_distribution, eval_out_of_distribution} (six cells) and `webshop`: env {0..4} x rollout {0} x {default} (five cells). `--env-seeds`, `--rollout-seeds`, and `--splits` override the axes; the deprecated `--eval-seeds` is an alias for `--env-seeds`. One independent validation process runs per cell under `evaluations/<identity>/<run_id>/env-<e>/rollout-<r>/<split>`. After execution the runner writes `summary.json` and `per_cell.tsv`; failed cells are preserved with their error and excluded only from the mean, and each metric reports `count`, `mean`, sample SD (n-1), SEM, and per-axis breakdowns over `env_seed`/`rollout_seed`/`split`. Validation is chunked into microbatches (`val_micro_batch_size`, default 32) and the trainer also emits `val_microbatch_metrics.jsonl` per cell so a mid-eval failure preserves earlier microbatches. Evaluation requires a merged Hugging Face checkpoint (a `config.json` plus model weights); a sharded FSDP checkpoint must be merged first.

Method-specific KL is explicit in the method profile, not the CLI. `grpo` carries an actor KL penalty to the frozen reference (`use_kl_loss=true`, `kl_loss_type=low_var_kl`, `kl_loss_coef=0.01`, matching the legacy 8-GPU formal run); the OPD/GTL methods set `use_kl_loss=false` explicitly because their divergence-to-teacher lives in the advantage (`grpo_opd`, `sod`, `atod`) or a dedicated reverse-KL loss (`global-2`), never as an actor KL-to-reference penalty. The fixed-weight OPD baseline is registered as `grpo_opd`; the legacy loss-space `pure_opd` name is intentionally not registered, because reusing it for this advantage-space implementation would make unlike objectives appear comparable. The adaptive baseline is `sod` (`mode=stepwise`) and the time-scheduled baseline is `atod` (fixed-time coefficient annealing with T-DUR). The CLI never sets `use_kl_loss` or `kl_loss_*` on its own. Per-dataset legacy 8-GPU parameters come from `gtl_runner.profiles` and are applied for both train and eval; they differ per dataset (ALFWorld: tensor-parallel 1, GPU memory utilisation 0.6, PPO mini/micro 256/32, rollout/ref log-prob 32, gamma 0.95, eval split OOD; WebShop: tensor-parallel 2, GPU memory utilisation 0.45, PPO mini/micro 64/4, rollout/ref log-prob 8, `use_small=true`, `human_goals=false`, max response length 1024). Both profiles enable `reuse_weights_across_turns=true`, so one rollout phase performs one FSDP-to-vLLM synchronization rather than repeating it every environment turn. The universal legacy values `data.truncation=left` and `env.history_length=2` live in the CLI base overrides. User Hydra overrides are preserved only when explicitly passed and applied last. Each run writes `run_config.json` (manifest with the resolved config layers and provenance) and `RUN_ARGV.txt`.

External-teacher methods inspect the loaded student and teacher `vocab_size` values before workers start. When the student embedding vocabulary is larger, vLLM receives `allowed_token_ids=range(min(teacher_vocab_size, len(tokenizer)))`, so generated IDs are valid both for the teacher and for vLLM's tokenizer-level validation. This covers the Qwen2.5 7B student (`152064`) with the local 3B teacher (`151936`) and tokenizer (`151665`) by masking IDs `[151665, 152064)`. A tokenizer that actually maps normal tokens outside the teacher range is rejected rather than silently masked.

Agent-system multi-turn rollouts emit one assistant response per training row and therefore do not create veRL built-in tool-loop `loss_mask`. The trainer normalizes their existing `response_mask` into `loss_mask` before GRPO and actor update; an explicit tool-loop mask still takes precedence.

WebShop uses the persistent JDK under `${GTL_ROOT}/java/jdk/java-21-openjdk-amd64`. The shared environment also sets a bounded JVM heap/stack (`_JAVA_OPTIONS`), serial GC, one dataset worker, and a best-effort process limit suitable for its per-environment Lucene workers.

W&B online mode is selected only when a key is present. If online initialization still fails, tracking retries once in offline mode under `${GTL_ROOT}/wandb`.

## `run.log` buffering: why `PYTHONUNBUFFERED=1` is load-bearing

`run.log` collects both the trainer's stdout and its stderr, so the `console` logger's per-step metrics (`step:<N> - critic/score/mean:... - val/success_rate:...`) and the Hydra config dump both land on disk — `grep '^step:' run.log` gives the curve without W&B or the session logs under `/tmp/ray`.

That only holds because `gtl_runner/cli.py::_run_command` injects `PYTHONUNBUFFERED=1` into the child. A subprocess writing stdout to a *file* is block-buffered (4 KB); only stderr is line-buffered. Without the injection, `run.log` shows the tqdm progress bars (stderr) and nothing else: the per-step metrics either arrive in delayed blocks, or — if the run is SIGTERMed or otherwise interrupted — are **lost entirely**, surviving only in the ephemeral `/tmp/ray/session_*/logs/worker-*.out`, which a reboot erases. Preserve that line when touching the stdout redirection.

Measured on 2026-09-14: a SIGTERMed 1.5B run had **0 of its 10 steps'** metrics in `run.log` (all of them only in `worker-*.out`), while a same-config healthy run flushed every step immediately.

**So do not judge how far an interrupted run got from `run.log` alone.** Recover from `/tmp/ray/session_*/logs/worker-*.out` (`grep '^step:'`) first, or read the offline W&B run directly with `scripts/gtl/teacher_score.py <wandb_run_dir> --dump` (which already handles wandb 0.29 storing keys under `nested_key`).

The vendored ALFWorld and WebShop environment packages and the `verl.single_controller.base.register_center` package were exported from the internal development tree; runtime-only local changes were deliberately excluded.
