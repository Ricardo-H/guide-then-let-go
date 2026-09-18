# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
# Copyright 2026 the Guide-Then-Let-Go authors.
#
# The verl-agent notice above covers the env_package architecture this file
# follows. The ScienceWorld implementation itself is the work of this project;
# see ../SOURCE.md for a measured per-item provenance statement.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
import random

import ray
import gym
import numpy as np

VARIATIONS_IDX_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'variations_idx')
#: RLVMR's own checked-in index, vendored verbatim.  Set-equal to what
#: ``gen_variations_idx.py`` derives from the jar but NOT order-equal, and the
#: sampler draws by *position*, so the ordering is what decides which variations a
#: given seed evaluates.  See :func:`load_variations_idx`.
RLVMR_REFERENCE_IDX_DIR = os.path.join(VARIATIONS_IDX_DIR, 'rlvmr_reference')

# Episode return for a solved task, matching the 0-10 band ALFWorld and WebShop
# use.  The reward is binary and terminal (RLVMR's ``10.0 * float(won)``), so the
# return is exactly 0.0 or 10.0 -- ScienceWorld's partial-credit score does not
# leak into it.  See SOURCE.md for why we follow RLVMR here rather than shaping a
# dense per-step reward out of the score delta.
MAX_EPISODE_REWARD = 10.0
# Full credit in ScienceWorld's own 0-100 currency.  The simulator clamps its score to
# 1.0 exactly when its own isCompleted() fires (Goal.scala:117 vs :125-129), so this is
# the score-side half of the completion test; see SOURCE.md, "the Scala-level judgement
# chain".  We require it *in addition to* the raw flag rather than instead of it,
# because int(round(100 * score)) at scienceworld.py:421 rounds 1 - 1/(n(n+1)) up to
# 100 once a task has >= 14 ordered subgoals -- on its own this threshold would be
# LOOSER than the flag, not stricter.
STRICT_SUCCESS_SCORE = 100


def load_variations_idx(generalization_level: int, split: str, ordering: str = 'jar'):
    """Return the ``[[task_id, variation], ...]`` list for one level and split.

    ``generalization_level`` selects RLVMR's L0/L1/L2 partition:

    * ``0`` -- ``test`` is the jar's **dev** variations: seen tasks, held-out
      variations (in-distribution).
    * ``1`` -- ``test`` is the jar's **test** variations: seen tasks, unseen
      variations (out-of-distribution).
    * ``2`` -- ``train`` and ``test`` are **disjoint task sets** (19 vs 10):
      unseen tasks.

    L0 and L1 share one ``train`` list, but L2's is different, so callers must
    load ``train`` from the same level they evaluate -- do not hardcode level 0.
    Regenerate these files with ``gen_variations_idx.py`` after a ``scienceworld``
    version bump.

    ``ordering`` selects WHICH COPY of the index to read, and it is load-bearing
    rather than cosmetic:

    * ``'jar'`` (default) -- the files ``gen_variations_idx.py`` derives from the
      installed jar.  Reproducible from the pinned wheel, and what every training
      run has used, so ``p_T`` is measured against this ordering.
    * ``'rlvmr'`` -- RLVMR's own copy, which is **not redistributed with this
      project** (upstream is NOASSERTION).  Fetch it with
      ``scripts/gtl/download_rlvmr_index.py``; absent, this raises.

    The two are **set-equal but not order-equal** (``test_index_sets_match_but_order_differs``
    pins this).  Because :meth:`SciWorldEnvs.reset` draws by *position* into the
    list, the same seed over the two orderings selects two almost disjoint
    subsamples -- measured at 7/128 overlap on L0 test.  So an eval that wants to
    be item-for-item comparable to RLVMR's Table 1 must read *their* ordering,
    while training must keep reading ours or every measured ``p_T`` is invalidated.
    """
    if ordering not in ('jar', 'rlvmr'):
        raise ValueError(f"ordering must be 'jar' or 'rlvmr', got {ordering!r}")
    directory = RLVMR_REFERENCE_IDX_DIR if ordering == 'rlvmr' else VARIATIONS_IDX_DIR
    path = os.path.join(directory, f'L{generalization_level}_idx.json')
    if not os.path.exists(path):
        if ordering == 'rlvmr':
            raise FileNotFoundError(
                f"Missing RLVMR reference index {path}. This project does not "
                f"redistribute it (upstream license is NOASSERTION); fetch it with "
                f"'python scripts/gtl/download_rlvmr_index.py'. Training does not "
                f"need it -- only ordering='rlvmr' evaluation does."
            )
        raise FileNotFoundError(
            f"Missing ScienceWorld variation index {path}. Generate it with "
            f"'python {os.path.join(os.path.dirname(VARIATIONS_IDX_DIR), 'gen_variations_idx.py')}'."
        )
    with open(path) as handle:
        payload = json.load(handle)
    if split not in payload:
        raise KeyError(f"Split '{split}' not in {path}; have {sorted(payload)}")
    return payload[split]


def rlvmr_variation_draw(seed: int, num_processes: int, pool: list, val_pass: int = 1):
    """Reproduce the ``(task_id, variation)`` list RLVMR's Nth validation pass scores.

    RLVMR does not ship an eval entry point: its published ScienceWorld numbers are
    the ``val/success_rate`` its *training* run logs every ``test_freq`` steps.  On
    that path each environment worker is a separate process that seeds the **Python
    ``random`` module** with ``seed + worker_index`` and then draws its own variation
    independently::

        random.seed(seed)                                  # seed = base + worker_index
        task_id, task_variation = random.choice(variations_idx)   # once at worker start
        ...
        elif cmd == 'reset':
            task_id, task_variation = random.choice(variations_idx)   # once per reset

    Three consequences we have to reproduce rather than improve on:

    * the draw is **per worker**, not per group, and therefore **with replacement**
      across workers -- their 128-episode validation batch holds ~122 distinct
      variations, not 128;
    * the streams are independent, so worker ``i``'s draw depends only on ``seed + i``
      and on how many resets have happened;
    * every validation pass advances all streams, so pass ``p`` scores a *different*
      sample than pass ``p-1`` (measured overlap between their pass 1 and pass 31:
      8/128).  ``val_pass`` therefore has to name which pass we are reproducing --
      for a 150-step run with ``test_freq=5`` and ``val_before_train=True``, step 150
      is pass 31.

    This reconstruction assumes nothing else in their worker consumes the ``random``
    module between draws.  That holds in their code: ``ScienceWorldEnv`` is constructed
    *before* ``random.seed``, and py4j/gym do not touch Python's ``random``.

    ``random.Random(s)`` is used instead of reseeding the global module because the two
    are the same Mersenne Twister with the same seeding -- asserted by
    ``test_module_level_random_matches_instance``, since the whole reconstruction rests
    on it.
    """
    if val_pass < 1:
        raise ValueError(f'val_pass is 1-based, got {val_pass}')
    if not pool:
        raise ValueError('rlvmr_variation_draw needs a non-empty pool')
    draws = []
    for worker_index in range(num_processes):
        stream = random.Random(seed + worker_index)
        # One draw at worker construction, then one per reset; pass p is draw p+1.
        for _ in range(val_pass + 1):
            pick = stream.choice(pool)
        draws.append(tuple(pick))
    return draws


# -----------------------------------------------------------------------------
# Ray remote worker actor -----------------------------------------------------
# -----------------------------------------------------------------------------

class SciWorldWorker:
    """Ray remote actor hosting one ``ScienceWorldEnv`` instance.

    Each instance owns a JVM subprocess (py4j gateway), so exactly one actor is
    created per parallel environment.  The JVM is reused across episodes: only
    ``load()`` is repeated, which measures at 0.02-0.11s versus 0.6s for a JVM
    boot, so re-loading is much cheaper than recreating the actor.
    """

    def __init__(self, seed, env_kwargs):
        # Lazy import so the JVM is launched inside the actor, not in the driver.
        from scienceworld import ScienceWorldEnv

        env_kwargs = dict(env_kwargs or {})
        self.simplifications_preset = env_kwargs.get('simplifications_preset', 'easy') or ''
        self.env_step_limit = env_kwargs.get('env_step_limit', 100)
        jar_path = env_kwargs.get('jar_path', None)

        # ``serverPath=None`` selects the jar bundled in the scienceworld wheel.
        self.env = ScienceWorldEnv(None, jar_path, envStepLimit=self.env_step_limit)
        self.task_names = self.env.get_task_names()
        self.task_id = None
        self.last_nonneg_score = 0

    def reset(self, task_id, variation):
        """Load ``(task_id, variation)`` and start a fresh episode."""
        task_id = int(task_id)
        variation = int(variation)
        task_name = self.task_names[task_id]

        self.env.load(task_name, variation, self.simplifications_preset)
        obs, info = self.env.reset()
        self.task_id = f'{task_name}/{variation}'
        self.last_nonneg_score = 0

        info = self._enrich(dict(info or {}), obs)
        info['won'] = False
        info['strict_won'] = False
        info['rlvmr_won'] = False
        info['simulator_completed'] = False
        info['simulator_truncated'] = False
        info['task_score'] = 0.0
        return obs, info

    def step(self, action):
        """Advance one step, converting ScienceWorld's verdict into our reward."""
        obs, _score_delta, done, info = self.env.step(action)

        # Read the simulator's own completion flag BEFORE anything else touches the
        # gateway, mirroring the order in which the wrapper reads it.
        raw_completed = self._simulator_completed(info)

        info = self._enrich(dict(info or {}), obs)

        score = int(info.get('score', 0))

        # ScienceWorld's step() conflates THREE terminations into one ``done``
        # (scienceworld/scienceworld.py:422-436: ``isCompleted = server.getCompleted()``,
        # then ``if numMoves > envStepLimit: isCompleted = True``, then
        # ``if score < 0: isCompleted = True``).  Only the first is a real ending, and
        # the raw flag is computed and then thrown away, so we ask the gateway again.
        #
        # The step-limit termination is NOT excluded by pinning env_step_limit above
        # env.max_steps, because one rollout turn can consume many simulator ticks:
        # ``wait`` advances 10 at once, so 30 turns can burn 300 ticks against a limit
        # of 100.  Left in, it hands the policy a reward-hacking route -- spam ``wait``
        # until the JVM truncates, and whatever partial credit has accumulated turns
        # into ``done and score > 0``.  It is not hypothetical: the first 150-step 1.5B
        # GRPO teacher found it at ~step 119 and went from 4% to 98% "success" with ZERO
        # episodes reaching score >= 100, 125 of its last 127 successful trajectories
        # ending in ``wait``, and 56% of their actions being ``wait``.
        truncated_by_simulator = int(info.get('moves', 0)) > self.env_step_limit
        info['simulator_truncated'] = bool(truncated_by_simulator)
        info['simulator_completed'] = bool(raw_completed)

        # The reward gate: the trajectory must have ACTUALLY solved the task.  All three
        # clauses are deliberate and, in a healthy run, redundant with each other --
        # ``isCompleted()`` alone already means "every ordered subgoal satisfied, in
        # order" and already forces score == 100.  They are kept as a conjunction so
        # that any disagreement between the flag, the score and the tick budget resolves
        # to *no* reward: we would rather drop a genuine win than pay for a fake one.
        # The last clause also refuses the corner where the goal is completed on the very
        # step that overruns the tick budget; that is a real completion, but it is
        # unreachable by farming ``wait`` and losing it costs us nothing.
        #
        # This is a deliberate divergence from RLVMR, which gates on
        # ``done and score > 0`` (kept below as a reference metric).  The two agree
        # except on the truncation path -- see SOURCE.md.
        info['won'] = bool(
            raw_completed
            and score >= STRICT_SUCCESS_SCORE
            and not truncated_by_simulator
        )
        reward = MAX_EPISODE_REWARD * float(info['won'])

        # Reference-only: the score-side half of the test on its own.  Reported so a
        # disagreement with ``won`` is visible -- score >= 100 without the flag is the
        # >= 14-subgoal rounding corner, the flag without score >= 100 would mean the
        # clamp identity in SOURCE.md no longer holds in the installed wheel.
        info['strict_won'] = bool(score >= STRICT_SUCCESS_SCORE)

        # Reference-only: RLVMR's literal definition, so our numbers stay comparable to
        # its Table 1 and so the truncation exploit remains legible if it ever recurs (a
        # policy farming it drives this up while ``won`` stays flat).  Never rewarded.
        info['rlvmr_won'] = bool(done and score > 0)

        # Mean-score metric in ScienceWorld's own 0-100 currency, normalised to
        # 0-1. ScienceWorld drops the score to -100 on a task-failing action, so
        # we carry the last non-negative score forward -- the convention SwiftSage
        # states ("used their last non-negative scores for evaluation"). Without
        # it the mean lands around -50 and is comparable to no published number.
        if score >= 0:
            self.last_nonneg_score = score
        info['task_score'] = self.last_nonneg_score / 100.0

        return obs, reward, done, info

    def get_available_actions(self):
        """Compact action hint shown to the policy."""
        return self._action_hint()

    def get_possible_actions(self):
        """Fully-grounded action/object combinations (used as the action pool)."""
        return self.env.get_valid_action_object_combinations()

    def close(self):
        self.env.close()

    # ------------------------------------------------------------------
    # Internals ---------------------------------------------------------
    # ------------------------------------------------------------------

    def _simulator_completed(self, raw_info):
        """The simulator's own ``isCompleted()``, read straight from the JVM.

        ``scienceworld.py:422-436`` computes exactly this flag and then OR-folds two
        unrelated terminations (tick budget exhausted, score < 0) into it before
        returning, so the value we need is never forwarded and has to be asked for
        again.  ``PythonInterface.getCompleted()`` is the same method the wrapper
        called, and it is unaffected by the wrapper's local reassignments; the extra
        py4j round trip is negligible next to the
        ``get_valid_action_object_combinations()`` call ``_enrich`` already makes.

        If a future wheel drops the accessor, fall back to the score identity proven in
        SOURCE.md (completed <=> score == 100) and NOT to ``done`` -- the fallback must
        never be able to admit a truncated episode.
        """
        server = getattr(self.env, 'server', None)
        getter = getattr(server, 'getCompleted', None)
        if getter is None:
            return int((raw_info or {}).get('score', 0)) >= STRICT_SUCCESS_SCORE
        return bool(getter())

    def _action_hint(self):
        """Templates + in-scope objects rather than their cross product.

        ``get_valid_action_object_combinations()`` returns ~1k-3k grounded
        strings, which would dominate the prompt; the template/object form is
        ~250 tokens and carries the same information.
        """
        templates = self.env.get_possible_actions()
        objects = self.env.get_possible_objects()
        return (
            f"Valid_actions: {templates}, OBJ needs to be replaced with one of "
            f"the following objects: {objects}\n"
            f" example: <action>focus on door</action>"
        )

    def _enrich(self, info, obs):
        info['observation_text'] = obs
        info['available_actions'] = self._action_hint()
        info['possible_actions'] = self.env.get_valid_action_object_combinations()
        info['task_description'] = self.env.get_task_description()
        info['task_id'] = self.task_id
        return info


# -----------------------------------------------------------------------------
# Vectorised Ray environment --------------------------------------------------
# -----------------------------------------------------------------------------

class SciWorldEnvs(gym.Env):
    """A vectorised, Ray-based wrapper around ``ScienceWorldEnv``.

    ``info`` dictionaries returned by :py:meth:`step` and :py:meth:`reset` always
    carry ``'available_actions'`` (the prompt hint), ``'possible_actions'`` (the
    grounded action pool), ``'task_description'``, ``'won'`` and ``'task_score'``.
    """

    def __init__(
        self,
        seed: int,
        env_num: int,
        group_n: int,
        resources_per_worker: dict,
        is_train: bool = True,
        env_kwargs: dict = None,
    ) -> None:
        super().__init__()

        # Initialize Ray if not already initialized
        if not ray.is_initialized():
            ray.init()

        self.group_n = group_n
        self.env_num = env_num
        self.num_processes = env_num * group_n
        self.is_train = is_train
        if not is_train: assert group_n == 1

        self._rng = np.random.RandomState(seed)

        self._env_kwargs = dict(env_kwargs or {})
        self.variations_idx = self._env_kwargs.pop('variations_idx')
        # RLVMR-compatible sampling is an EVAL-ONLY caliber; see reset().
        self.rlvmr_sampling = bool(self._env_kwargs.pop('rlvmr_sampling', False))
        self.rlvmr_val_pass = int(self._env_kwargs.pop('rlvmr_val_pass', 1))
        if not self.variations_idx:
            raise ValueError('ScienceWorld requires a non-empty variations_idx')
        if self.rlvmr_sampling:
            if self.group_n != 1 or self.is_train:
                # Their sampler draws per worker, so a group's members would each
                # start on a different task and the group-relative advantage would
                # be a cross-task baseline.  Refuse rather than silently degrade.
                raise ValueError(
                    'rlvmr_sampling reproduces RLVMR\'s per-worker draw, which has no '
                    f'group semantics; it is eval-only (got group_n={self.group_n}, '
                    f'is_train={self.is_train})'
                )
            self._rlvmr_draws = rlvmr_variation_draw(
                seed, self.num_processes, self.variations_idx, self.rlvmr_val_pass,
            )
        elif self.env_num > len(self.variations_idx):
            # Only our own sampler promises distinctness; RLVMR's draws with
            # replacement, so this bound does not apply to it.
            raise ValueError(
                f'env_num={self.env_num} exceeds the {len(self.variations_idx)} available '
                f'(task, variation) pairs; episodes within a step must be distinct'
            )

        # -------------------------- Ray actors setup --------------------------
        env_worker = ray.remote(**resources_per_worker)(SciWorldWorker)
        self._workers = []
        for i in range(self.num_processes):
            worker = env_worker.remote(seed + (i // self.group_n), self._env_kwargs)
            self._workers.append(worker)

        self.prev_available_actions = [None for _ in range(self.num_processes)]
        self.prev_possible_actions = [None for _ in range(self.num_processes)]

    # ------------------------------------------------------------------
    # Base API ----------------------------------------------------------
    # ------------------------------------------------------------------

    def step(self, actions: list):
        if len(actions) != self.num_processes:
            raise ValueError(
                f'Expected {self.num_processes} actions, got {len(actions)}',
            )

        # Send step commands to all workers
        futures = []
        for worker, action in zip(self._workers, actions):
            futures.append(worker.step.remote(action))

        # Collect results
        results = ray.get(futures)
        obs_list, reward_list, done_list, info_list = [], [], [], []
        for i, (obs, reward, done, info) in enumerate(results):
            obs_list.append(obs)
            reward_list.append(reward)
            done_list.append(done)
            info_list.append(info)

            self.prev_available_actions[i] = info['available_actions']
            self.prev_possible_actions[i] = info['possible_actions']

        return obs_list, reward_list, done_list, info_list

    def reset(self):
        if self.rlvmr_sampling:
            # Reproduce the exact (task, variation) list RLVMR's Nth validation pass
            # scores, so our number is item-for-item comparable to their Table 1
            # rather than a different subsample of the same pool.  Fixed for the
            # lifetime of this env: a managed eval is one validation pass, and
            # advancing the streams here would score a pass they never reported.
            #
            # One reset per validation pass therefore has to hold, which means the
            # whole eval set must arrive as a single batch.  Refuse a second reset
            # instead of quietly scoring the same variations twice, which is what a
            # microbatched val_batch_size would do (4 x 32 over a 128-row file would
            # report a 4x-duplicated 128 as if it were 128 independent episodes).
            self._rlvmr_resets = getattr(self, '_rlvmr_resets', 0) + 1
            if self._rlvmr_resets > 1:
                raise RuntimeError(
                    'rlvmr_sampling reproduces one named validation pass, so the eval '
                    'set must arrive in a single batch, but reset() was called '
                    f'{self._rlvmr_resets} times. Set data.val_batch_size to the full '
                    f'eval size ({self.num_processes} here), as RLVMR\'s run_sciworld.sh does.'
                )
            pairs = self._rlvmr_draws
        else:
            # Draw one (task, variation) per *group* and repeat it across the group,
            # so every rollout in a GRPO group starts from the same state and their
            # returns are comparable. Drawing per worker would make the group
            # advantage meaningless.
            idx = self._rng.choice(len(self.variations_idx), size=self.env_num, replace=False)
            idx = np.repeat(idx, self.group_n)
            pairs = [self.variations_idx[int(i)] for i in idx]

        # Send reset commands to all workers
        futures = []
        for worker, (task_id, variation) in zip(self._workers, pairs):
            futures.append(worker.reset.remote(task_id, variation))

        # Collect results
        results = ray.get(futures)
        obs_list, info_list = [], []
        for i, (obs, info) in enumerate(results):
            obs_list.append(obs)
            info_list.append(info)

            self.prev_available_actions[i] = info['available_actions']
            self.prev_possible_actions[i] = info['possible_actions']

        return obs_list, info_list

    # ------------------------------------------------------------------
    # Convenience helpers ----------------------------------------------
    # ------------------------------------------------------------------

    @property
    def get_available_actions(self):
        return self.prev_available_actions

    @property
    def get_admissible_commands(self):
        return self.prev_available_actions

    @property
    def get_possible_actions(self):
        return self.prev_possible_actions

    def close(self):
        if getattr(self, '_closed', False):
            return

        # Close all workers and kill Ray actors.  ``_workers`` may be missing
        # entirely: __init__ validates its arguments before creating any actor, so a
        # rejected configuration leaves a half-built object whose __del__ would
        # otherwise raise AttributeError and bury the real error message.
        workers = getattr(self, '_workers', [])
        close_futures = []
        for worker in workers:
            close_futures.append(worker.close.remote())

        # Wait for all workers to close
        ray.get(close_futures)

        # Kill all Ray actors
        for worker in workers:
            ray.kill(worker)

        self._closed = True

    def __del__(self):  # noqa: D401
        self.close()


# -----------------------------------------------------------------------------
# Factory helper --------------------------------------------------------------
# -----------------------------------------------------------------------------

def build_sciworld_envs(
    seed: int,
    env_num: int,
    group_n: int,
    resources_per_worker: dict,
    is_train: bool = True,
    env_kwargs: dict = None,
):
    """Mirror *build_webshop_envs* so higher-level code can swap seamlessly."""
    return SciWorldEnvs(
        seed=seed,
        env_num=env_num,
        group_n=group_n,
        resources_per_worker=resources_per_worker,
        is_train=is_train,
        env_kwargs=env_kwargs,
    )
