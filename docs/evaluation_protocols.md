# Evaluation Protocols and Task Support

This document defines the canonical task profiles and evaluation protocols for
this release and states, per task, whether it is actually supported by the
managed runtime. The paper reports three tasks, with ScienceWorld added as a
generalization check. ALFWorld and WebShop are
runtime-verified; Search-QA source, assets, CLI integration, real retrieval,
real environment episode, and one-step GPU train/checkpoint/merge smoke are
verified, while formal teacher completion and managed evaluation remain pending.

## Task support summary

| Task | Environment package | Managed train/eval CLI | Status in this release |
|---|---|:--:|---|
| ALFWorld | `agent_system/environments/env_package/alfworld` | Yes | **Supported / verified** |
| WebShop | `agent_system/environments/env_package/webshop` | Yes | **Supported / verified** |
| Search-QA | `agent_system/environments/env_package/search` | Yes | **Runtime smoke verified; formal training/evaluation pending** |
| ScienceWorld | `agent_system/environments/env_package/sciworld` | Yes | **1.5B and 7B GRPO teachers trained to step 150, `p_T` measured and registered; managed evaluation running under the RLVMR caliber** |

Search-QA may be selected with `--dataset search` for command generation. An
executed run additionally requires the Search-R1 parquet files, E5 corpus/index
and model, and a healthy retriever at `SEARCH_URL`; strict preflight rejects a
run when these are absent.

## What the error bars measure — read before comparing across tasks

The managed eval reports mean / sample SD / SEM over the cells of an
`env_seeds x rollout_seeds x splits` grid, but **the two seed axes measure different
things, and the tasks do not agree on which one to sweep**:

| Task | Swept | Pinned | Therefore the `±` measures |
|---|---|---|---|
| ALFWorld | rollout seed `0,1,2` | `env.seed=0` | generation sampling only |
| Search-QA | rollout seed `0,1,2` | `env.seed=0` | generation sampling only |
| WebShop | env seed `0,1,2` or `0..4` | rollout seed `0` | task sampling only |
| ScienceWorld | rollout seed `0,1,2` | `env.seed=0`, task list pinned by `rlvmr_val_pass` | generation sampling on a fixed exam |

`env.seed` selects *which tasks are drawn* — WebShop's
`envs.py` draws `self._rng.choice(self.goal_idxs, ...)` and ScienceWorld's is
structurally identical, while ALFWorld's `self.env.seed(seed)` decides which games its
own iterator serves. So a task that pins `env.seed` reports a `±` that excludes the
task-sampling variance entirely, and with a 128-episode sample that term dominates:
the binomial SE alone is ~±3 points at `p ≈ 0.13`, against SEMs of ~±1 point when only
the generation seed moves.

This split is historical, not principled, and is **not yet unified**. Until it is,
a table placing an ALFWorld `±` next to a WebShop `±` needs a footnote, and a
single-task claim should say which axis it swept. Widening a task's grid is cheap
(`--env-seeds 0,1,2 --rollout-seeds 0,1,2` is 18 cells) and is the right fix.

## ALFWorld — supported

- **Environment package:** `agent_system/environments/env_package/alfworld`
  (vendored ALFWorld 0.4.2, MIT; see its `LICENSE`).
- **Managed config:** `alfworld/AlfredTWEnv`, `max_steps=50`,
  `max_prompt_length=2048`, project `opd2_alfworld`, skills `skills/alfworld`.
  The integration reads `agent_system/environments/env_package/alfworld/configs/config_tw.yaml`
  and uses the oracle/text controller (no visual inference required).
- **Data:** ALFWorld PDDL, TextWorld games, and optional detectors. Obtain via
  `alfworld-download -f` for a generic install, or place persistently under
  `$ALFWORLD_DATA` for a site deployment. See `deployment.md`.
- **Verification:** real rollout, update, trajectory, and checkpoint verified.
- **Canonical evaluation command:**

  ```bash
  scripts/gtl/eval_alfworld.sh \
    --method grpo \
    --student /path/to/base-model \
    --checkpoint <checkpoint-dir>/actor_hf \
    --env-seeds 0 --rollout-seeds 0,1,2 \
    --splits eval_out_of_distribution,eval_in_distribution \
    --run-id train-1-formal --gpus 8 --val-size 128 \
    --wandb offline --execute
  ```

## WebShop — supported

- **Environment package:** `agent_system/environments/env_package/webshop`
  (vendored WebShop, MIT; see `webshop/webshop/LICENSE.md`).
- **Managed config:** `Webshop`, `max_steps=15`, `max_prompt_length=4096`,
  project `opd2_webshop`, skills `skills/webshop`.
- **Data:** item files (`items_shuffle_1000.json`, `items_ins_v2_1000.json`,
  `items_human_ins.json`) and a prebuilt Lucene index
  (`search_engine/indexes_1k/`). Obtain from the upstream WebShop project;
  the vendored `setup.sh` does not download/build these automatically.
- **Runtime:** Lucene search runs inside each Ray environment worker (no
  separate Flask server). Requires OpenJDK 21; `scripts/gtl_env.sh` sets
  `JAVA_HOME` and bounded JVM options (`-XX:+UseSerialGC -Xss512k -Xmx1g`).
- **Verification:** Java/Lucene and real training verified.
- **Canonical evaluation command:**

  ```bash
  scripts/gtl/eval_webshop.sh \
    --method grpo \
    --student /path/to/base-model \
    --checkpoint <checkpoint-dir>/actor_hf \
    --env-seeds 0,1,2,3,4 --rollout-seeds 0 \
    --run-id train-1-formal --gpus 8 --val-size 128 \
    --wandb offline --execute
  ```

## Search-QA — runtime smoke verified; formal protocol completion pending

- **Environment source:** the complete Search package, including the vendored
  SkyRL-Gym subset, was selectively imported from ATOD upstream commit
  `5843790`. Its core `envs.py` and `projection.py` match the proven OPID copies.
- **Managed profile:** `env_name=search`, `max_steps=4`, history length 4,
  prompt/response lengths 4096/512, train batch 128, training-time validation
  batch 512, `train.parquet`, the paper launchers' separately prepared
  `test_2048.parquet`, and top-k 3. The exact construction of `test_2048` is not
  encoded in the retained preprocessing helper and must be recovered before
  formal evaluation; the runner intentionally does not invent a sampling rule.
  These settings are frozen
  from `examples/atod_trainer/run_search_atod_qwen3_*.sh`, rather
  than inferred from ALFWorld or WebShop.
- **Action/reward contract:** `<search>...</search>` returns an
  `<information>...</information>` observation; `<answer>...</answer>` ends the
  episode and uses the inherited normalized exact-match reward.
- **Retriever contract:** single-query POST `/retrieve` with `query`, `topk`,
  and optional `return_scores`; the response must contain list-valued `result`.
  The canonical dense stack is `intfloat/e5-base-v2`, `e5_Flat.index`,
  `wiki-18.jsonl`, and top-k 3.
- **Current verification:** source imports, projection, answer normalization,
  reward, mocked and real search→answer episodes, a real E5/FAISS-GPU query,
  one-step GPU GRPO, checkpoint save/load, FSDP-to-HF merge, and merged-model
  loading pass. The recovered site assets include the original 2,048-row
  evaluation artifact used by the existing GTL deployment. Three formal GRPO
  teacher runs are in progress; final checkpoints and managed evaluation cells
  remain pending.
- **Evaluation grid:** the runner intentionally defaults to one provisional
  cell (`env_seed=0`, `rollout_seed=0`) until the actual GTL Search sampling
  semantics are validated. Do not present this as a formal multi-seed protocol.

Managed dry-run entry points are:

```bash
scripts/gtl/train_search.sh --method sod_grpo_opd \
  --student /path/to/student --teacher /path/to/teacher
scripts/gtl/eval_search.sh --method prompt_only \
  --student /path/to/base-model --checkpoint /path/to/merged-hf
```

An executed run must first pass `scripts/gtl/setup_envs.sh search` and retriever
health preflight. `scripts/gtl/with_search_retriever.sh` is the managed
lifecycle wrapper: it starts one retriever, records its PID/argv/URL/log under
`logs/search-retriever/`, waits for a schema-valid response, runs the supplied
train/eval command, and terminates only the process it started. The site also
supports separately scoped persistent retrievers for isolated formal jobs.
Until the formal runs, final merges, and evaluation cells complete, describe
Search-QA as **runtime-smoke verified, not formally evaluated**.

## ScienceWorld — environment smoke verified; not trained

- **Source:** `agent_system/environments/env_package/sciworld`. Upstream is **RLVMR**
  (`github.com/Tencent/DigitalHuman/tree/main/RLVMR`, arXiv:2507.22844), not OPID:
  OPID's `sciworld` package is a byte-identical vendoring of RLVMR's, verified file by
  file. Rewritten here onto verl-agent's Ray actor pattern. It is
  **not** a verl-agent environment package — verl-agent and SkillRL
  ship only alfworld/appworld/gym_cards/search/sokoban/webshop. Provenance and the
  itemised diff against RLVMR are in
  `agent_system/environments/env_package/SOURCE.md`.
- **Simulator:** the `scienceworld==1.2.3` wheel, which bundles its own
  `scienceworld.jar`; `env.sciworld.jar_path` defaults to `null` to use it. Each env
  worker owns one JVM via py4j, so the JVM count is
  `train_batch_size * group_size + val_batch_size` — 256 at the managed defaults.
  `JAVA_HOME` must point at the bundled OpenJDK 21, which `scripts/gtl_env.sh` does.
- **Splits:** RLVMR's three generalization levels over 29 tasks (`use-thermometer`
  excluded, as RLVMR excludes it), generated from the pinned jar by
  `gen_variations_idx.py` rather than committed as a blob.  The labels use the
  conventional seen/unseen vocabulary, which is also what RLVMR's own Table 2 calls
  these levels (Seen-L0 / Unseen-L1 / Unseen-L2):

  | `--splits` | level | train | test | held out |
  |---|---|--:|--:|---|
  | `seen` | L0 | 3322 | 1661 | variations (ScienceWorld dev) |
  | `unseen` | L1 | 3322 | 1684 | variations (ScienceWorld test) |
  | `unseen_task` | L2 | 2242 | 549 | **10 whole tasks** |

  `seen` and `unseen` are ScienceWorld's *own* dev/test partitions: its API exposes only
  `get_variations_train/dev/test` and it has no native seen/unseen concept (ALFWorld does,
  and its `eval_in_distribution`/`eval_out_of_distribution` point straight at
  `valid_seen`/`valid_unseen`, which is why those two labels are *not* renamed).  RLVMR's
  only edits to the official data are dropping `use-thermometer` (270/135/135, exactly
  what turns 3592/1796/1819 into 3322/1661/1684) and constructing `unseen_task`.  The
  index *filenames* keep RLVMR's `L{0,1,2}` numbering because those files are checked
  byte-for-byte against `rlvmr_reference/`; the pre-rename labels
  `eval_in_distribution` / `eval_out_of_distribution` / `eval_unseen_task` stay accepted
  as aliases so runs launched before the rename remain replayable from their
  `RUN_ARGV.txt`.

  `seen` and `unseen` share one train set; **`unseen_task`'s is a disjoint 19-task
  subset**, so `train` must be loaded from the same level being evaluated — that coupling
  lives in `env_manager.SCIWORLD_EVAL_LEVELS`. Because the label picks the *training*
  partition too, **`unseen_task` is not in the default eval grid** (the default is
  `seen,unseen` x 3 rollout seeds = 6 cells): a task-level generalization number only
  means something for a checkpoint trained on those 19 tasks, and our teachers train on
  all 29, so that cell would report held-out *variations* of tasks the model has trained
  on while looking like an L2 number. RLVMR trains one run per level for exactly this
  reason (their script pins `generalization_level` and names the experiment after it). To
  report L2, train a 19-task run and pass `--splits unseen_task` explicitly. `--check`
  re-verifies the files against
  the jar after a wheel bump, and `--check --against-rlvmr` additionally proves set
  equality with the verbatim RLVMR index kept in `variations_idx/rlvmr_reference/`.
- **Comparability:** the protocol matches RLVMR item for item —
  `simplifications_preset=easy`, `max_steps=30`, `history_length=2`,
  `success = (done and score > 0)`, `reward = 10 * success`,
  `use_invalid_action_penalty=false` — so our GRPO/GiGPO
  baselines are directly comparable to RLVMR's Table 1 (Qwen2.5-1.5B and 7B). Scores
  under different presets are not comparable, so the preset is pinned by the profile.
- **Matching their hyperparameters does NOT make you sit the same exam, and this cost
  us a bogus 8-point gap once.** With every argv row above matched, our 128 evaluated
  variations and theirs had **9 in common**. Three causes, none of them visible in
  their shell script:
  1. *Sampler.* Their `sciworld/envs.py` seeds the global Python `random` module per
     worker (`random.seed(seed + i)`) and each worker calls
     `random.choice(variations_idx)` itself — a per-worker draw, hence **with
     replacement** (their 128-episode batch holds 122 distinct variations). Ours draws
     once centrally, without replacement, and `np.repeat`s across each group.
  2. *Index ordering.* Our jar-derived index is set-equal but **not order-equal** to
     their checked-in copy, and the draw indexes by position, so one seed over the two
     orderings picks two almost disjoint samples (7/128 overlap on L0 test).
     `--against-rlvmr` compared sets only, which is why this stayed invisible; it now
     reports the ordering difference as well.
  3. *Call path.* RLVMR ships no eval entry point — their published numbers are the
     `val/success_rate` readings of their own training run, at `val_batch_size=128` in
     one batch. Our managed eval used `val_micro_batch_size=32`, i.e. four draws of 32,
     which is a third distinct sample.

  The managed eval therefore defaults to their caliber
  (`env.sciworld.rlvmr_eval_compat=true`, `rlvmr_val_pass=31`,
  `data.val_batch_size=128`): it reads their ordering, reproduces their per-worker
  draw, and advances to the pass their step-150 reading came from, so the two numbers
  are a *paired* comparison on the same 128 questions. `rlvmr_val_pass=31` follows from
  `test_freq=5` + `val_before_train=True` + 150 steps (16-row parquet at
  `train_batch_size=16`, so one step per epoch). Implementation:
  `load_variations_idx(..., ordering='rlvmr')` and `rlvmr_variation_draw()`, pinned by
  `tests/trainer/test_sciworld_sampling.py`. The caliber is recorded per run in the
  manifest's `resolved_config.eval_caliber`; the three sciworld eval runs from before
  2026-09-17 carry no such record and are the old caliber.
- **Training deliberately does NOT adopt their sampler.** Their `seed_i = seed + i` runs
  over all `env_num * group_n` workers, so a GRPO group's 8 rollouts each start on a
  different task (verified: 8 distinct tasks in every one of the 16 groups) and the
  group mean/std becomes a cross-task baseline rather than a per-task one. This is a
  defect rather than a design choice — **their own WebShop wrapper in the same repo does
  it correctly**, with `seed + (i // group_n)` and `np.repeat(base_seeds, group_n)`.
  Adopting it would also invalidate every measured `p_T`, which is taken against our
  index ordering. Corroborating symptom on their side: their 1.5B GRPO scores *below*
  plain SFT on L1/L2 (13.7/10.9 vs 18.0/12.5), and ETO beats GRPO everywhere.
- **Their numbers carry sampling noise they do not report.** The paper states no seed
  count, no repeats, no error bars, and does not say whether the main table is the best
  or the final checkpoint. Most of their cells are exactly `k/128` (21.1 = 27/128,
  26.6 = 34/128, 10.9 = 14/128), so `n = 128` and the binomial SE is ~±3.6 points. They
  also re-draw the eval set every validation pass (their pass 1 and pass 31 share 8/128
  variations), so a best-over-31 checkpoint choice would be worth several points on its
  own. Sweep `--override env.sciworld.rlvmr_val_pass=<1..31>` to measure that directly.
- **`use_invalid_action_penalty=false` is part of the reward definition here, not a
  tuning knob.** RLVMR's own `run_alfworld.sh` sets it `True` and its `run_sciworld.sh`
  sets `False`; the asymmetry is theirs and it is principled — ALFWorld has a closed
  14-verb vocabulary, so an unparseable action is a format error, whereas ScienceWorld
  takes free-form natural-language commands and reports unrecognised ones through the
  observation text. Because our `BASE_OVERRIDES` carry the ALFWorld value, the sciworld
  profile has to override it, and it only wins because the profile list is emitted after
  the base list (Hydra is last-wins). Guarded by
  `tests/trainer/test_gtl_runner.py::test_sciworld_disables_invalid_action_penalty`,
  which asserts the *last* emitted occurrence so an override-ordering regression is caught
  too. The justification is provenance and nothing else: we have **no** measurement of the
  penalty's effect on final quality, because the one penalty-on run that reached step 150
  was contaminated by the truncation exploit described in the next bullet.
  A corollary for method choice: the "use `grpo_zvar` for new managed GRPO" advice exists
  because ALFWorld/WebShop keep the penalty on and hit an `advantage=-1e5` explosion every
  step; on ScienceWorld the trigger is absent, so plain `grpo` is both safe and
  byte-comparable to RLVMR.
- **The ScienceWorld reward is paid only for an absolutely completed trajectory, and that
  is a deliberate divergence from RLVMR.** ScienceWorld's `step()` raises one `done` flag
  for three different endings — genuine completion, `numMoves > envStepLimit`, and
  `score < 0` — and discards the raw completion flag it computed, so RLVMR's
  `done and score > 0` also fires when the simulator's tick budget merely runs out.
  Pinning `env_step_limit` above `env.max_steps` does **not** close this, because one
  rollout turn can consume many ticks: `wait` advances 10 at a time, so 30 turns can burn
  300 against a limit of 100. Left in, it is a reward-hacking route worth a full 10.0 for
  doing nothing, and the first 150-step 1.5B GRPO teacher found it at ~step 119: success
  climbed 4% → 98% while `strict_success_rate` (score ≥ 100) went to **zero**, 125 of its
  last 127 successful validation trajectories ended in `wait`, and 56% of the actions in
  them were `wait`. `envs.py` therefore reads the flag back off the py4j gateway and gates
  the reward on `server.getCompleted() and score >= 100 and not simulator_truncated` — all
  three together, so any disagreement between them resolves to *no* reward. Verified
  against a live JVM: 10 `wait`s give `moves=110`, `getCompleted()=False`, reward 0.0,
  while task 0's 39-action gold path gives `score=100` and `getCompleted()=True`. Pinned by
  `tests/trainer/test_sciworld_success.py`. Comparability is preserved rather than dropped:
  RLVMR's literal predicate is still logged as `rlvmr_success_rate`, which is the row to
  quote against their table — and also the alarm, since a truncation-farming policy drives
  it up while `success_rate` stays flat. Their published 13.7–21.1% is plainly not such a
  policy, so gating on real completion makes us *more* comparable to their table, not less.
- **Judging a run by its curve.** Watch `strict_success_rate`, `rlvmr_success_rate` and
  `simulator_truncated_ratio` alongside `success_rate`. The exploit's signature is
  `rlvmr_success_rate` and truncation rising while `success_rate` and `strict_success_rate`
  stay flat; under the current gate it can no longer be *rewarded*, but it can still be
  *learned as noise*, so the metrics are still worth reading.
  No trustworthy claim about how long the low-reward phase legitimately lasts exists yet —
  the only 150-step run we have was contaminated by the exploit from step ~119 on, so its
  "phase transition" measured the hack, not learning.
- **`env_step_limit=100` is deliberately above `max_steps=30`, but that inequality is
  necessary and NOT sufficient.** Keeping the rollout loop, rather than the JVM, in charge
  of the 30-turn truncation is still right — but it does not make `done` mean "genuinely
  finished", because a turn can spend up to 10 simulator ticks (`wait`). The actual guard
  against counting a truncated episode as a win is the completion flag plus the
  `info['moves']` check in `envs.py` (previous bullets). Both are pinned:
  `tests/trainer/test_gtl_runner.py::test_sciworld_env_step_limit_stays_above_max_steps`
  for the inequality, `tests/trainer/test_sciworld_success.py` for the success definition.
- **Metrics.** `success_rate` (the simulator's own `isCompleted()`) is the headline and is
  the signal the GTL global gate consumes, so `p_T` must be measured in the same caliber.
  `rlvmr_success_rate` (`done and score > 0`) is reference only and is what compares to
  RLVMR Table 1. `sciworld_task_score` reports ScienceWorld's own 0-100 score normalized to
  0-1 for the ScienceWorld-paper / SwiftSage convention, carrying the last non-negative
  score forward because ScienceWorld drops the score to -100 on a task-failing action
  (SwiftSage's stated convention). `strict_success_rate` (`score >= 100`) is reference only
  and should track `success_rate` exactly.
- **Status:** the trainer→env→JVM path is verified end to end, including the full
  256-JVM managed configuration (257 came up at `train_batch_size=16`, host RAM peak
  345G of 2014G; CPU, not GPU, is the ceiling — at `num_cpus=0.2` per worker,
  `train_batch_size=128` asks Ray for 230 of 192 cores and hangs during startup without
  raising). A 150-step 1.5B GRPO teacher is **in progress**; until it finishes, `p_T` is
  **not measured** and there is no registry entry, and `global-2` hard-fails on an
  unregistered teacher by design. Until a measured `p_T` and the 9 eval cells are
  complete, describe ScienceWorld as **environment-verified, teacher training in
  progress, not evaluated**, and keep it out of results tables.

## Evaluation protocol (managed runtime)

The unified eval CLI is the canonical protocol for supported tasks.

- **One process per cell.** ALFWorld evaluates `env_seed=0` across rollout seeds `0,1,2` and ID/OOD splits; WebShop evaluates env seeds `0..4` with rollout seed `0`. ScienceWorld uses `env_seed=0`, rollout seeds `0,1,2`, and the two variation-level splits — `seen` and `unseen` (6 cells) — because its test variations are fixed and the only sampling variance is in generation. `unseen_task` is opt-in, and only valid for a checkpoint trained on its own 19 tasks.
- **Per-cell outputs.** Each cell writes its own manifest, log, status, trajectories, and `metrics.json` under `$GTL_EVALUATION_ROOT/<dataset>/<method>/<student>/teacher-<teacher>/<run-id>/env-<e>/rollout-<r>/<split>/`.
- **Aggregate outputs.** After all cells run, the CLI writes:
  - `summary.json` — expected/completed/failed cells, per-cell outcomes, mean, sample SD, SEM, and axis summaries.
  - `per_cell.tsv` — one row per cell, including both seed axes, split, return code, error, and metrics.
- **Failure isolation.** A failed cell remains explicit in the aggregate and does **not** prevent later cells from running.
- **Seed semantics.** `env.seed` initializes training environments and validation uses `env.seed + 1000`. ALFWorld therefore passes `env_seed=0`, not `1000`; WebShop intentionally sweeps `env_seed=0..4`. Rollout randomness is controlled separately.

## Formal GRPO queue (supported tasks)

The paper's ALFWorld and WebShop GRPO baselines were run one after the other on all eight GPUs of a single node with a fresh local Ray runtime (`RAY_ADDRESS=local`), not concurrently -- a single run already saturates the node. Use `scripts/gtl/train_alfworld.sh` and `train_webshop.sh` in sequence, in a detached tmux session; each writes its own `logs/<run-id>/run.log`.
