Vendored from an internal OPID development tree (agent_system/environments/env_package) on 2026-09-05.
Vendored to remove runtime dependence on a pod-local development checkout.
Upstream package licensing remains in the copied subdirectories (see alfworld/LICENSE and webshop/webshop/LICENSE.md).

sciworld/ (added 2026-09-16)
---------------------------
No RLVMR content is redistributed here. What we share with RLVMR is the
ScienceWorld experimental PROTOCOL, deliberately, so our baselines are comparable
to its Table 1. The implementation is ours.

Provenance of the reading: our wrapper reached us through an internal OPID
checkout (github.com/jinyangwu/OPID), and on 2026-09-16 we fetched
github.com/Tencent/DigitalHuman @ 84a8581 (RLVMR/code/agent_system/environments/
env_package/sciworld/) and found OPID's envs.py and all three
variations_idx/L{0,1,2}_idx.json **byte-identical** to RLVMR's -- i.e. OPID's
ScienceWorld package is a verbatim vendoring of RLVMR's, not original work. Cite
RLVMR for the protocol:

  Zhang et al., "RLVMR: Reinforcement Learning with Verifiable Meta-Reasoning
  Rewards for Robust Long-Horizon Agents", arXiv:2507.22844 (2025).
  Repository Tencent/DigitalHuman, LICENSE.txt (GitHub reports NOASSERTION).

Because that license is NOASSERTION, this release ships none of their files.
Measured position, per item (line counts exclude blanks and comments; "substantive"
means unique lines longer than 25 characters):

  envs.py           539 lines, ours. Ray actors (`SciWorldWorker` wrapped in
                    `ray.remote`); RLVMR's 191-line version uses
                    torch.multiprocessing `mp.Process` with pipe remotes and a
                    `_worker` function. 19 of our 207 substantive lines also
                    appear upstream, and all 19 are interface method names
                    required by verl-agent's env API
                    (`get_admissible_commands`, ...), loop headers
                    (`for i in range(self.num_processes):`), list initialisers,
                    and the gym return tuple. None is creative expression.
  projection.py     69 lines, following verl-agent's Apache-2.0
                    alfworld/projection.py, which RLVMR also builds on. Shares
                    17 lines with that Apache-2.0 file and only 7 with RLVMR --
                    and those 7 are a subset of the 17 (the `<think>` tag
                    extraction idiom, the CJK rejection regex, `valids` init).
                    The RLVMR overlap is therefore inherited from Apache-2.0
                    upstream, not taken from RLVMR.
  variations_idx/   L{0,1,2}_idx.json are generated locally from the installed
                    ScienceWorld jar by gen_variations_idx.py. Ours are sorted;
                    RLVMR's are shuffled. Set-equal, not order-equal.
  variations_idx/rlvmr_reference/
                    Empty in a fresh checkout and git-ignored. RLVMR's own index
                    is fetched on demand, under upstream's terms, by
                    scripts/gtl/download_rlvmr_index.py, which pins their commit
                    and verifies sha256. Only ordering='rlvmr' evaluation and
                    `gen_variations_idx.py --against-rlvmr` read it; training
                    never does, and the tests covering it skip when it is absent.
                    See that directory's README.md.

We tried to derive their ordering by rule so that even the optional fetch would be
unnecessary: it is a shuffle, the task groups themselves are permuted, and no
seeded `random.Random` / `numpy.RandomState` shuffle over 2000 seeds reproduces
more than one task group. Their file is the only way to reproduce their sample,
which is why reproducing it is opt-in rather than vendored.

RLVMR in turn builds on verl-agent's env_package architecture, which is what the
"Copyright 2025 NTU / verl-agent (GiGPO) team" header on these files attributes:
that boilerplate is byte-identical to verl-agent's own alfworld/projection.py. It is
correct attribution for the architecture and is NOT evidence that the verl-agent team
wrote the ScienceWorld wrapper -- verl-agent ships only alfworld, appworld, gym_cards,
search, sokoban and webshop, as does SkillRL, and a commits query for the path
agent_system/environments/env_package/sciworld in verl-agent returns empty.

Underlying benchmark: ScienceWorld (github.com/allenai/ScienceWorld, Apache-2.0,
"Copyright 2022 Cognitive AI Lab and Allen Institute for Artificial Intelligence");
Wang, Jansen, Cote, Ammanabrolu, "ScienceWorld: Is your Agent Smarter than a 5th
Grader?", EMNLP 2022, arXiv:2203.07540.

Protocol: identical to RLVMR by design
--------------------------------------
We follow RLVMR's ScienceWorld protocol exactly, so our GRPO / GiGPO baselines are
directly comparable to its Table 1 (which reports Qwen2.5-1.5B and 7B -- our scale).

NOTE, added 2026-09-17: the table below compares SETTINGS, and settings turned out not
to be sufficient.  Two protocols can agree on every row here and still score different
questions, which is exactly what happened -- our evaluated 128 variations and theirs
overlapped by 9.  See "Sampling: where identical settings still diverge" below before
placing any number of ours beside one of theirs.

  setting                | RLVMR                     | here
  -----------------------|---------------------------|--------------------------
  tasks                  | 29 (use-thermometer out)  | same
  levels                 | L0 / L1 / L2              | same (labelled seen /
                         |                           |   unseen / unseen_task)
  L0 pairs               | 3322 train / 1661 test    | same
  L1 pairs               | 3322 train / 1684 test    | same
  L2 pairs               | 2242 train / 549 test     | same
  success                | done and score > 0        | server.getCompleted() and
                         |                           |   score >= 100 and not
                         |                           |   simulator-truncated
                         |                           |   (see env_step_limit below;
                         |                           |   theirs kept as
                         |                           |   rlvmr_success_rate)
  reward                 | 10.0 * float(won)         | same
  invalid_action_penalty | False                     | same (see below)
  simplifications_preset | easy                      | same
  env.max_steps          | 30                        | same
  env_step_limit (JVM)   | 100 (ScienceWorld default)| same
  history_length         | 2 (build_text_obs default)| same
  group_size / train/val | 8 / 16 / 128              | same
  ppo_mini_batch_size    | 256                       | same
  tensor_parallel_size   | 1                         | same
  optim.lr               | 1e-6                      | same
  total_epochs           | 150                       | same
  max_prompt_length      | 6000                      | same
  max_response_length    | 1024                      | same
  ppo_micro_batch/gpu    | 16                        | same
  gpu_memory_utilization | 0.5                       | same
  generalization_level   | 0                         | 1 (see below)

Naming: the split labels are seen / unseen / unseen_task rather than L0 / L1 / L2.  This
is a renaming, not a different protocol -- RLVMR's own Table 2 labels these levels
Seen-L0 / Unseen-L1 / Unseen-L2.  The variations_idx filenames keep the L-numbering
because they are checked against rlvmr_reference/ -- by pair SET, not byte for byte; the
orderings differ, which matters more than it sounds and is treated under "Sampling"
below -- and the pre-rename
eval_in_distribution / eval_out_of_distribution / eval_unseen_task strings are still
accepted as aliases.  Note also that seen/unseen are ScienceWorld's OWN dev/test
partitions: the simulator exposes only get_variations_train/dev/test (30 tasks,
3592/1796/1819 variations) and has no native seen/unseen concept, so RLVMR's two edits to
the official data are dropping use-thermometer (270/135/135, which is exactly what turns
3592/1796/1819 into 3322/1661/1684) and constructing L2 / unseen_task.

generalization_level is the one row that differs, and it is not a training difference:
levels 0 and 1 share one train set, so the label only picks which partition the
in-training val pass reports.  We report the harder one (level 1 = unseen), matching what
our ALFWorld profile does; RLVMR's script reports level 0.  The published numbers come
from the managed eval grid, which sweeps all three labels regardless.

Sampling: where identical settings still diverge
-----------------------------------------------
Every row above can match and the two protocols still sit different exams.  Measured on
2026-09-17: the 128 L0-test variations RLVMR's step-150 validation scores and the 128 our
managed eval scored had 9 in common.  Three independent causes, none of them a setting.

1. THE SAMPLER ITSELF.  Their envs.py starts each environment as its own process, seeds
   the GLOBAL Python random module with `seed + worker_index`, and has every worker pick
   its own variation:

       random.seed(seed)                                    # seed = base + worker_index
       task_id, task_variation = random.choice(variations_idx)     # at worker start
       ...
       elif cmd == 'reset':
           task_id, task_variation = random.choice(variations_idx) # once per reset

   That is a per-worker draw, so it is WITH replacement across workers -- their
   128-episode validation batch holds 122 distinct variations, not 128.  Ours draws once
   from a central RandomState, without replacement, and np.repeats each pick across its
   group.

   On the training side this is not merely different, it is a defect we declined to
   inherit: `seed_i = seed + i` runs over all env_num * group_n workers, so each of a
   GRPO group's 8 rollouts starts on a DIFFERENT task (verified: 8 distinct tasks in
   every one of the 16 groups at train_batch_size=16, group_n=8).  The group mean/std is
   then a cross-task baseline, not a per-task one, and GRPO degrades toward a
   batch-normalised REINFORCE.  The decisive evidence that this is unintended is inside
   their own repo: their WebShop wrapper -- same structure, same file layout -- does it
   correctly, with `seed + (i // group_n)` per worker and
   `np.repeat(base_seeds, group_n)` in reset().  Only the ScienceWorld wrapper deviates.
   A corroborating symptom in their published numbers: their 1.5B GRPO scores BELOW
   plain SFT on L1/L2 (13.7/10.9 against 18.0/12.5) and ETO beats GRPO everywhere, which
   is a strange shape for an RL method and a natural one for a broken group baseline.

2. THE INDEX ORDERING.  Our L*_idx.json is derived from the jar (reproducible from the
   pinned wheel); theirs is a checked-in blob.  The two are set-equal but NOT
   order-equal, and the draw indexes the list BY POSITION, so the same seed over the two
   orderings selects almost disjoint samples -- 7/128 overlap on L0 test.  The claim
   "checked byte-for-byte against rlvmr_reference/" in the Naming section above was
   never true of the generated files: --against-rlvmr compared pair SETS, which is the
   right test for "our split is their split" and is precisely why this second difference
   stayed invisible.  It now also reports the ordering difference.

3. THE CALL PATH.  RLVMR ships no eval entry point.  Their Table 1 numbers are the
   val/success_rate readings their own training run logs every test_freq steps, at
   val_data_size=128 arriving as ONE batch.  Our managed eval is a separate
   val_only=true process that used val_micro_batch_size=32, i.e. four draws of 32 from
   the same stream -- a third distinct sample.

Consequences, all scoped to the val side so that training and every measured p_T stay
on our ordering and our per-group draw:

  - load_variations_idx(..., ordering='rlvmr') reads their copy.
  - rlvmr_variation_draw() reproduces their per-worker stream, including the draw their
    worker makes at construction, and takes a val_pass number because they RE-DRAW every
    validation pass (their pass 1 and pass 31 overlap by 8/128).  With test_freq=5,
    val_before_train=True and 150 steps their val lands on steps 0,5,...,150, so their
    step-150 reading is pass 31.
  - The sciworld profile sets eval_val_batch_size=128 so the eval arrives in one batch;
    SciWorldEnvs refuses a second reset under this sampler rather than silently scoring
    the same 128 variations twice.
  - env.sciworld.rlvmr_eval_compat defaults to false in ppo_trainer.yaml (a training run
    validates repeatedly and must keep re-drawing) and the managed eval CLI turns it on.
    Each run records the protocol in its manifest under resolved_config.eval_protocol.

Pinned by tests/trainer/test_sciworld_sampling.py, including a golden head of the
step-150 sample so a refactor cannot quietly redefine which exam we sit.

One more thing their side carries and does not report: the paper states no seed count,
no repeats and no error bars, and never says whether Table 1 is the best or the final
checkpoint.  Most of their cells are exactly k/128 (21.1 = 27/128, 26.6 = 34/128,
10.9 = 14/128), so n = 128 and the binomial SE is ~3.6 points; combined with a fresh
draw every pass, a best-over-31 selection would be worth several points by itself.
Sweeping rlvmr_val_pass over 1..31 measures that directly.

use_invalid_action_penalty is a REWARD-definition row, not a knob, and the reason it is
False needs stating carefully because the first explanation written here was WRONG.  It
claimed the asymmetry is ALFWorld (closed 14-verb vocabulary, so an unparseable action is a
format error) versus ScienceWorld (free-form natural-language commands, so -0.1 per
unrecognised command taxes ordinary exploration).  RLVMR ships THREE ScienceWorld launchers
and the same environment gets both values:

  script                          | use_invalid_action_penalty | epochs | init
  --------------------------------|----------------------------|--------|-------------------
  grpo_trainer/run_sciworld.sh    | False                      | 150    | Qwen2.5-1.5B-Instruct
  gigpo_trainer/run_sciworld.sh   | True                       | 150    | Qwen2.5-1.5B-Instruct
  rlvmr_trainer/run_sciworld.sh   | True                       | 100    | COLD_START_MODEL_PATH

So the split is per METHOD, not per environment, and False is an attribute of the weakest
baseline rather than a property of ScienceWorld.  RLVMR's paper then reports that same
baseline as exhibiting high repetitive and invalid action rates (Figure 1; Section 4.3
measures GRPO-7B at 21.5% repetitive / 14.8% invalid on L0 against RLVMR's 2.3% / 5.6%) and
names its own fix "the format penalty and the reward for exploring new states" -- the
missing penalty is part of what they argue against.  We keep it False regardless, because
the teacher's whole job is to reproduce their GRPO baseline and a p_T measured under a
different reward is not comparable to their Table 1.  Our CLI BASE_OVERRIDES carry the
ALFWorld value universally, so the sciworld profile overrides it and only wins because the
profile list is emitted after the base list (Hydra is last-wins).  Guarded by
test_sciworld_disables_invalid_action_penalty, which asserts the LAST emitted occurrence so
an override-ordering regression is caught too.

The observable cost of leaving it off is real and is RLVMR's documented failure mode rather
than a defect of this port: over the first 17 steps of the teacher run the fraction of
turns failing projection.py's format check rose 9-12% -> 16-22% -> 31-38.5%, while the
validation pass stayed at 3-6%.  Roughly 90% of those turns omit the <action> tag and 10%
keep it but drop <think>.  Nothing in the reward references format, and projection.py falls
back to actions[i][-30:] when the tag is missing, so the bare command still executes: there
is no gradient pulling format back.  Note this is invisible in the log, because
episode/valid_action_ratio is computed only inside apply_invalid_action_penalty
(ray_trainer.py) and that function is skipped when the penalty is off -- the numbers above
came from parsing trajectory dumps.  Note also that RLVMR's published "Invalid Action Rate"
means actions invalid in the current STATE, which is a different and much larger quantity
here: "No known action matches that input." follows about 67% of all turns and 71.4% even
of format-valid ones.

The claim that the penalty prevents learning is separately NOT supported.  The penalty-on
control run does learn: its training episode/success_rate sat at 0-8% for ~115 steps and
then went through a phase transition (0.086 at step 118 -> 0.273 at 120 -> 0.617 at 127),
with the in-training val pass jumping 0.039 -> 0.406 between steps 110 and 120.  That run
is, however, the one voided by the truncation exploit described below, and the transition
coincides with it, so those figures must be re-measured before being cited.  The penalty's
documented side effect is independent of that: near-total early failure makes within-group
std ~0, so the residual -0.1 divided by std drove critic/advantages/min to -1e5 on 50 of
the first 85 steps -- before the exploit began, hence probably still valid.  Two
methodological consequences worth carrying: judge a ScienceWorld GRPO run at step >= ~130,
never mid-plateau, and never compare a training episode/success_rate against RLVMR's
Table 1, which is an eval-protocol number.

The training-side rows come from RLVMR's examples/grpo_trainer/run_sciworld.sh. Every row
is identical except generalization_level (argued above) and the success definition (argued
under env_step_limit). Two rows -- ppo_micro_batch/gpu
and gpu_memory_utilization -- were the only survivors of an ALFWorld inheritance
(32 / 0.6) and are throughput-only knobs -- micro-batch splits a mini-batch into
accumulation chunks, so 256/8 = 32 per GPU makes the gradient identical either way, and
gpu_memory_utilization only bounds vLLM's KV cache. They were matched once
a per-step probe run showed it was free: at bs16 over 3 steps each,
32/0.6 = 66.6s per step, RLVMR's 16/0.5 = 67.0s, 32/0.75 = 73.1s, against a
step-to-step spread of 10-13% (at bs16 only 16 task/variation pairs are drawn per step,
so episode lengths swing). The first two are indistinguishable and more KV cache
measurably fails to help, i.e. generation is not KV-bound here.

Step time at this configuration is ~67s, so the 150-step teacher run is ~2.8h on one
8xH200 node. Note the batch lever that the ALFWorld and WebShop scans used does NOT
transfer: those minimised time to a fixed TRAJECTORY budget, where a larger batch buys
fewer steps, whereas teacher_scores.py pins the budget at 150 STEPS. Step time rises
monotonically with batch here (bs16 67s, bs32 107s, i.e. ~bs^0.68), so RLVMR's bs16 is
simultaneously the reference configuration and the fastest route to step 150.

The two length caps are matched rather than argued away. Our ALFWorld/WebShop-inherited
4096/512 looked safe on the stage-1 smoke, which ran max_steps=10 and peaked at prompt
978 / response 294 -- but at the real max_steps=30 the response cap binds:
the same probe logged response_length/max of exactly 512.0 with
clip_ratio 0.001-0.003 at both bs16 and bs32. A clipped response is a truncated action,
which then draws actor.use_invalid_action_penalty, so that was a reward difference from
RLVMR rather than a padding one. The prompt cap never bound (max 1207 of 4096) and is
raised only so no length needs a "different but harmless" argument.

At the matched 1024 the cap still grazes: bs16 peaked at 1006, and bs32 reached 1024
itself on roughly one turn in 2000. That is RLVMR's own cap, so whatever it costs is
paid equally by the Table 1 numbers we compare against, and raising it further would
introduce a fresh divergence. Note the logged clip_ratio does NOT surface this --
response_length metrics are per turn, so the denominator is episodes x turns and a
single capped response rounds to "0.000". The probe therefore compares
response_length/max against the cap in RUN_ARGV.txt instead of trusting clip_ratio.

env_step_limit is the subtle one, and the reasoning that first went in here was WRONG in
an important way, so it is worth stating carefully.  It is deliberately ABOVE max_steps,
which is right: the rollout loop should own the 30-turn truncation, not the JVM (lowering
it to 30, as OPID's fork does, would make the JVM fire `done` on every truncation).  But
that inequality does NOT make `done` mean "genuinely finished".  ScienceWorld's step()
sets `isCompleted` on three different conditions -- server.getCompleted(), then
`numMoves > envStepLimit`, then `score < 0` -- and a single rollout turn can consume many
simulator ticks, because `wait` advances 10 at a time.  So 30 turns can burn 300 ticks
against a limit of 100, and `done and score > 0` fires on a merely-truncated episode that
happens to hold partial credit.

That is a reward-hacking route worth the full 10.0, and it was taken: the first 150-step
1.5B GRPO teacher discovered it around step 119 and climbed from 4% to 98% success while
strict_success_rate (score >= 100) fell to ZERO, 125 of its last 127 successful validation
trajectories ended in `wait`, and 56% of the actions in those trajectories were `wait`.
envs.py therefore requires `not simulator_truncated` (info['moves'] > env_step_limit) for
a win, and the manager reports simulator_truncated_ratio so this can never again hide
inside a rising success_rate.  This is a deliberate deviation from RLVMR's code: their
definition is the unguarded one, hence exploitable in principle too, but their published
13.7-21.1% is plainly not a truncation-farming policy, so excluding the artifact makes our
numbers MORE comparable to their table rather than less.  Guarded by
tests/trainer/test_sciworld_success.py (success definition) and
tests/trainer/test_gtl_runner.py::test_sciworld_env_step_limit_stays_above_max_steps
(the inequality).

What `done and score > 0` actually means (the Scala-level judgement chain)
-------------------------------------------------------------------------
The argument above stops at the Python wrapper, which is the lossy layer.  The
authoritative judgement lives in the Scala simulator, and reading it changes how the
success row in the protocol table should be understood, so it is worth writing down.
Line numbers are allenai/ScienceWorld at the 1.2.3 tag; the wrapper is the installed
wheel (site-packages/scienceworld/scienceworld.py).

  Goal.scala:96-121            score()        -- the only place a score is computed
  Goal.scala:125-129           isCompleted()  -- the only place completion is decided
  AgentInterface.scala:526-527, 537-538, 588-589
                               every return path takes BOTH from task.goalSequence
  PythonInterface.scala        getScore() / getCompleted() expose exactly those two
  scienceworld.py:421-436      the wrapper OR-folds getCompleted() with two more
                               conditions and drops the raw flag

`isCompleted()` is `curSubgoalIdx >= subgoals.length`: every ORDERED subgoal of the
task has been satisfied, in order.  That is genuine completion, not "the episode
stopped".  The conflation of the two is introduced entirely by the wrapper's two extra
assignments (`numMoves > envStepLimit`, `score < 0`) -- nothing in the simulator
confuses them.

score == 100 is EQUIVALENT to completed, in both directions:
  * completed  => curSubgoalIdx >= len, so scoreOrdered >= 1.0, so the
    `if (scoreTotal > MAX_SCORE) scoreTotal = MAX_SCORE` clamp at Goal.scala:117 gives
    exactly 1.0, i.e. 100.
  * not completed => curSubgoalIdx <= n-1, so scoreOrdered <= (n-1)/n, and the optional
    unordered bonus is capped at 1/(n+1) by construction (Goal.scala:107 divides
    1/(n+1) by the number of such subgoals), so score <= 1 - 1/(n(n+1)) < 1.

The consequence is that `done and score > 0` is NOT a partial-credit criterion, which is
the opposite of how it reads.  On a non-truncated episode `done` can only originate from
`isCompleted()` (score exactly 100) or from `score < 0`, and the `score > 0` clause does
nothing but delete the second.  `done` does all the work.  So the success row above is a
FULL-COMPLETION rate, RLVMR's Table 1 numbers are full-completion rates, and the reward
is 0.0 or 10.0 with nothing between not merely because of the multiplication but because
the predicate itself has no middle.

Two caveats, stated rather than glossed:
  * Optional unordered subgoals can be entirely unmet at score 100, because once
    scoreOrdered hits 1.0 the clamp swallows their bonus.  They are optional by name and
    do not gate isCompleted(), so this is the simulator's intent, not a leak.
  * `score = int(round(100 * getScore()))` (scienceworld.py:421) has a boundary: the
    not-completed upper bound 1 - 1/(n(n+1)) rounds to 100 once n >= 14.  So score >= 100
    can read as full credit one ordered subgoal early.  isCompleted() has no such corner.

strict_success_rate is therefore a RECONSTRUCTION of isCompleted(), up to that rounding
corner -- not an independent, stricter criterion.  In a healthy run it must be
bit-identical to success_rate, and a divergence between them IS the signature of the
truncation path opening.  Measured: the voided first teacher was identical on its first
111 of 150 steps and then split (step 120: success 0.273 against strict 0.008), whereas
across the two guarded runs as of 2026-09-17 -- the v4 teacher (92 steps) and the
penalty-on ablation (79 steps) -- all 171 logged steps are identical, with
simulator_truncated_ratio never exceeding 0.008 (= 1 episode of 128).

What changed on 2026-09-17 as a result
--------------------------------------

The analysis above says the reward gate can be made exact rather than merely guarded, and
we took that option: **a reward is paid only for an absolutely completed trajectory.**
`SciWorldWorker.step` now reads the raw flag back off the gateway and gates on the
conjunction

    server.getCompleted() and score >= 100 and not simulator_truncated

which is a deliberate divergence from RLVMR's `done and score > 0`.  Two earlier
decisions recorded here are hereby reversed, and the reasoning that reversed them:

  * *We do not reach past the wrapper for env.server.getCompleted()* -- reversed.  The old
    argument was that strict_success_rate already reconstructs the flag, so the extra py4j
    round trip buys only the rounding corner.  That is true of the *metric* and false of
    the *reward*: a reconstruction is a good enough thing to plot and not a good enough
    thing to pay for.  Cost measured at one extra call per step against the
    get_valid_action_object_combinations() call _enrich already makes -- unmeasurable.
    Verified live: 10 `wait`s give moves=110, getCompleted()=False, won=False, reward 0.0,
    while the 39-action gold path for task 0 gives score=100 and getCompleted()=True.
  * *won stays `done and score > 0`* -- reversed, though NOT by switching to `score >= 100`
    (the old objection to that predicate stands: the n >= 14 corner makes it looser).  All
    three clauses are required together, so any disagreement between the flag, the score
    and the tick budget resolves to *no* reward.  The conjunction also refuses a genuine
    completion landing on the very step that overruns the tick budget; that case is
    unreachable by farming `wait`, so losing it costs nothing.

Comparability with RLVMR's Table 1 is preserved rather than dropped: their literal
predicate is still computed and logged as rlvmr_success_rate.  It is now also the alarm --
a policy farming truncation drives rlvmr_success_rate up while success_rate stays flat.
The pre-registered acceptance condition ("success_rate may rise only if
strict_success_rate rises with it") still holds and is still a direct test of the
equivalence above, but it is no longer the only line of defence: under the new gate a
truncated episode cannot be rewarded even if the metrics were never read.

The reversal does not retroactively change any measured number -- on all 171 guarded steps
logged so far, success and strict were already identical, which is exactly the regime in
which the old and new gates agree.  It does mean a teacher whose p_T is quoted against
this code must have been trained under it.

Finally, completion here is verifiable but a PROXY for correctness.  isCompleted()
consults the 29 hand-written per-task Scala goal checkers under specifictasks/, which
test environment-state conditions (object in container, temperature reached, device
switched on) and not intent: a find task's checker accepts a `focus on X` that happened
to land on the right object.  That bounds what any ScienceWorld success number can mean,
ours and RLVMR's alike.

One mechanism from ActionWait.scala closes the env_step_limit argument above: bare `wait`
is not a one-tick no-op.  ActionWait.scala:41 registers `ActionExprOR(List("wait"))` as a
trigger for ACTION_NAME `wait10` (:35) whose `waitTime` is 10 (:17); the 1-tick form is a
separate class (:75).  So roughly ten `wait`s exhaust env_step_limit=100, which is how a
30-turn rollout reaches the JVM's truncation at all.

Two settings where OPID's fork diverges from RLVMR, and we follow RLVMR:
  * env_step_limit. RLVMR never sets it (ScienceWorld's default of 100 applies);
    OPID's run_sciworld.sh adds SCIWORLD_ENV_STEP_LIMIT=${...:-$MAX_STEPS}, i.e. 30.
  * history_length. RLVMR's SciWorldEnvironmentManager calls build_text_obs without
    passing it, so the method default of 2 applies -- the same value ALFWorld and
    WebShop use here; OPID's script sets HISTORY_LENGTH=5.
We had inherited both of OPID's values before 2026-09-16.

Deliberate differences from RLVMR (all six are ours, and only one touches the protocol)
--------------------------------------------------------------------------------------
  * The reward gate is the simulator's own isCompleted(), read raw off the py4j gateway
    and required together with score >= 100 and not-truncated, where RLVMR gates on
    `done and score > 0`. This is the one protocol row we change, it is the fix for the
    measured reward-hacking run, and it is only ever stricter; RLVMR's predicate is still
    logged as rlvmr_success_rate so their Table 1 remains a valid comparison. See "What
    changed on 2026-09-17" above.
  * The split is GENERATED, not vendored. RLVMR checks variations_idx in as opaque
    blobs; gen_variations_idx.py derives the same partition from the pinned jar's own
    get_variations_train/dev/test, so it is reproducible from the package version.
    `--against-rlvmr` proves the two agree as (task_id, variation) sets, against the
    verbatim copies in variations_idx/rlvmr_reference/. Note RLVMR vendored
    ScienceWorld 1.1.3 while we use the 1.2.3 wheel; the reference check is also what
    establishes that the task ordering did not shift between them.
  * envs.py is rewritten from torch.multiprocessing + mp.Pipe onto the Ray actor
    pattern used by build_webshop_envs (SciWorldWorker / SciWorldEnvs), so the
    trainer's env plumbing is uniform across datasets.
  * reset() draws distinct (task, variation) pairs per group and repeats each across
    the group (np.repeat of a replace=False choice), so all rollouts in one GRPO
    group share an initial state. RLVMR has each worker call random.choice
    independently, which gives group members different starting states -- for a
    group-relative advantage estimator that is a bug, not a design choice.
  * OPID's/RLVMR's vendored ScienceWorld Scala simulator source is NOT copied. The
    simulator comes from the pip wheel scienceworld==1.2.3, which bundles its own
    scienceworld.jar; that is why env.sciworld.jar_path defaults to null.
  * algorithm.compute_mean_std_cross_steps=false, from our CLI BASE_OVERRIDES
    (gtl_runner/cli.py:83), applies here too. The key does not exist anywhere in
    RLVMR's codebase or config, so their effective value is verl-agent's default of
    true: one advantage-normalisation sample per TURN. Ours dedupes by
    (index, traj_index) first, giving 8 trajectory-level samples per group, i.e.
    episode-level GRPO. This is a genuine, ours-only difference in the advantage
    estimator rather than a protocol row, and it is kept because episode-level
    normalisation is the standard reading of GRPO and because our ALFWorld and WebShop
    teachers were measured under the same setting -- flipping it for sciworld alone
    would buy comparability with RLVMR at the cost of comparability within our own
    teacher table.

Metrics
-------
Four are logged (plus the truncation counter); only the first is the reported headline
and only the first feeds the GTL progress gate.

  success_rate           The simulator's own isCompleted(), cross-checked against full
                         score and against the tick budget -- i.e. every ordered subgoal
                         satisfied, in order.  This is what episode/success_rate carries,
                         so it is also what p_T must be measured in, and it is what the
                         reward is paid for.  STRICTER than RLVMR's predicate; the two
                         agree except on the truncation path.
  rlvmr_success_rate     Reference only: RLVMR's literal `done and score > 0`.  This is
                         the row to quote against RLVMR Table 1.  It is also the alarm --
                         a policy farming simulator truncation drives this up while
                         success_rate stays flat.  Never rewarded, never read by the gate.
  sciworld_task_score    ScienceWorld's own 0-100 score, normalised to 0-1, for the
                         ScienceWorld-paper / SwiftSage convention (they report mean
                         score, not a success rate). ScienceWorld drops the score to
                         -100 on a task-failing action, so we carry the last
                         non-negative score forward -- SwiftSage's stated convention
                         ("used their last non-negative scores for evaluation").
                         Without it the mean lands near -50 and is comparable to
                         nothing.
  strict_success_rate    Reference only: the score-side half of the gate on its own
                         (score >= 100).  Should track success_rate exactly; a gap
                         upward is the >= 14-ordered-subgoal rounding corner, a gap
                         downward would mean the score/completion identity proved above
                         no longer holds in the installed wheel.

The field convention is genuinely split -- the ScienceWorld paper and SwiftSage
report mean score, RLVMR and the agentic-RL line report success rate -- which is why
we log both rather than picking one. The two are not two views of the same quantity:
the score is graded partial credit over subgoals, while the success rate is one bit
per episode that, per the section above, fires only on full completion.
