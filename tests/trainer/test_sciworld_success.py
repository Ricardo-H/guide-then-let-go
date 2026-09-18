# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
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
"""Guard the ScienceWorld success definition against the truncation exploit.

``SciWorldWorker.step`` turns the simulator's ``(obs, score, done, info)`` into our
``won`` / reward.  ScienceWorld's own ``step`` conflates three terminations into one
``done`` flag (``scienceworld/scienceworld.py:422-436``)::

    isCompleted = server.getCompleted()
    if numMoves > envStepLimit: isCompleted = True     # tick budget exhausted
    if score < 0:               isCompleted = True     # unrecoverable failure

Only the first is a real ending, and the raw flag is discarded, so we read it back off
the gateway and gate the reward on it: **a reward is paid only for an absolutely
completed trajectory**, cross-checked against full score and against the tick budget.

Counting the second termination as a win is a reward-hacking route, and it is not
hypothetical: the first 150-step 1.5B GRPO teacher found it at ~step 119 and climbed
from 4% to 98% "success" with **zero** episodes reaching score >= 100, 125 of its last
127 successful trajectories ending in ``wait`` (which advances 10 simulator ticks at a
time, so ~10 of them exhaust the budget of 100), and 56% of the actions in those
trajectories being ``wait``.

Pinning ``env_step_limit`` above ``env.max_steps`` does NOT prevent this, which is
why these tests exist: one rollout turn can consume many simulator ticks, so 30
turns can burn 300 ticks against a limit of 100.

These tests drive the wrapper with a fake simulator, so they need neither a JVM nor
the scienceworld wheel.
"""

import sys
import types

import pytest

from agent_system.environments.env_package.sciworld.envs import (
    MAX_EPISODE_REWARD,
    STRICT_SUCCESS_SCORE,
    SciWorldWorker,
)

ENV_STEP_LIMIT = 100


class _FakeSim:
    """Minimal stand-in for ``scienceworld.ScienceWorldEnv``.

    ``script`` is a list of ``(score, moves, completed)`` triples, one per step; the
    ``done`` it returns reproduces the real wrapper's three-way disjunction, and
    ``server.getCompleted()`` exposes the raw flag the wrapper throws away -- which is
    the whole point, since that flag is what gates our reward.
    """

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0
        self.completed = False
        self.server = self  # the real wrapper's py4j gateway object

    # -- the raw JVM accessor -------------------------------------------------
    def getCompleted(self):  # noqa: N802 - matches the Scala/py4j name
        return self.completed

    # -- surface the worker touches --------------------------------------------
    def get_task_names(self):
        return ['boil', 'find-plant']

    def load(self, *args, **kwargs):
        pass

    def reset(self):
        return 'start observation', {'score': 0, 'moves': 0}

    def close(self):
        pass

    def get_valid_action_object_combinations(self):
        return ['wait', 'look around']

    def get_possible_actions(self):
        return ['wait']

    def get_possible_objects(self):
        return []

    def get_task_description(self):
        return 'Your task is to boil water.'

    def step(self, action):
        score, moves, completed = self.script[self.calls]
        self.calls += 1
        self.completed = bool(completed)
        done = bool(completed) or moves > ENV_STEP_LIMIT or score < 0
        return 'obs', 0, done, {'score': score, 'moves': moves}


def _worker(script, monkeypatch):
    """Build a SciWorldWorker whose lazily-imported simulator is the fake."""
    module = types.ModuleType('scienceworld')
    module.ScienceWorldEnv = lambda *args, **kwargs: _FakeSim(script)
    monkeypatch.setitem(sys.modules, 'scienceworld', module)
    worker = SciWorldWorker(
        seed=0,
        env_kwargs={
            'simplifications_preset': 'easy',
            'env_step_limit': ENV_STEP_LIMIT,
            'jar_path': None,
        },
    )
    worker.reset(0, 0)
    return worker


def test_simulator_truncation_with_partial_credit_is_not_a_win(monkeypatch):
    """The exploit itself: budget exhausted, partial credit banked, no completion.

    This is exactly what the hacked teacher produced -- ``done`` is true only
    because ``moves`` passed the limit, and score is a leftover 10 of 100.  Before
    the fix this returned won=True and the full 10.0 reward.
    """
    worker = _worker([(10, ENV_STEP_LIMIT + 1, False)], monkeypatch)
    _obs, reward, done, info = worker.step('wait')

    assert done, 'the simulator still reports done; we only refuse to call it a win'
    assert info['simulator_truncated'] is True
    assert info['simulator_completed'] is False
    assert info['won'] is False
    assert reward == 0.0
    # RLVMR's literal predicate DOES fire here; it is reported, never rewarded.
    assert info['rlvmr_won'] is True


def test_genuine_completion_is_still_a_win(monkeypatch):
    """The simulator's own isCompleted() with full score: the only rewarded case."""
    worker = _worker([(100, 12, True)], monkeypatch)
    _obs, reward, done, info = worker.step('focus on plant')

    assert done
    assert info['simulator_truncated'] is False
    assert info['simulator_completed'] is True
    assert info['won'] is True
    assert reward == MAX_EPISODE_REWARD
    assert info['strict_won'] is True
    assert info['rlvmr_won'] is True


def test_partial_credit_without_completion_is_not_a_win(monkeypatch):
    """Banked partial credit is never a reward, however much of it there is.

    Only ``isCompleted()`` pays.  ScienceWorld's score is graded progress over
    subgoals, so 90 of 100 means "nearly", and the run that hacked the reward did so
    precisely by converting "nearly" into "won".  ``task_score`` still reports the
    progress, so nothing is lost from the metrics -- only from the reward.
    """
    worker = _worker([(90, 12, False)], monkeypatch)
    _obs, reward, _done, info = worker.step('focus on plant')

    assert info['won'] is False
    assert reward == 0.0
    assert info['strict_won'] is False
    assert info['task_score'] == pytest.approx(0.90)
    assert 90 < STRICT_SUCCESS_SCORE


def test_full_score_without_the_completion_flag_is_not_a_win(monkeypatch):
    """The >= 14-ordered-subgoal rounding corner must not buy a reward.

    ``int(round(100 * score))`` rounds ``1 - 1/(n(n+1))`` up to 100 once a task has
    14 or more ordered subgoals, so ``score >= 100`` is LOOSER than the flag there.
    The conjunction in ``envs.py`` exists for exactly this case; the two reference
    metrics are expected to disagree.
    """
    worker = _worker([(100, 12, False)], monkeypatch)
    _obs, reward, _done, info = worker.step('focus on plant')

    assert info['strict_won'] is True, 'the score-side half fires'
    assert info['simulator_completed'] is False, 'the simulator disagrees'
    assert info['won'] is False, 'so we refuse the reward'
    assert reward == 0.0


def test_missing_gateway_accessor_falls_back_to_the_score(monkeypatch):
    """A wheel without ``getCompleted()`` must still refuse the exploit.

    The fallback is the score identity (completed <=> score == 100), never ``done``.
    """
    worker = _worker([(10, ENV_STEP_LIMIT + 1, False)], monkeypatch)
    del worker.env.server

    _obs, reward, _done, info = worker.step('wait')

    assert info['won'] is False
    assert reward == 0.0


def test_negative_score_termination_is_not_a_win(monkeypatch):
    """Task-failing action: the simulator says done, the score says -100."""
    worker = _worker([(-100, 12, False)], monkeypatch)
    _obs, reward, done, info = worker.step('focus on the wrong thing')

    assert done
    assert info['won'] is False
    assert reward == 0.0
    # SwiftSage's convention: the reported task score keeps the last non-negative
    # value rather than collapsing the mean to about -50.
    assert info['task_score'] == 0.0


def test_task_score_carries_last_non_negative_score(monkeypatch):
    worker = _worker([(30, 5, False), (-100, 6, False)], monkeypatch)
    worker.step('do something good')
    _obs, _reward, _done, info = worker.step('do something fatal')

    assert info['task_score'] == pytest.approx(0.30)


def test_reaching_exactly_the_step_limit_is_not_truncation(monkeypatch):
    """The simulator's own comparison is ``moves > envStepLimit``, so mirror it.

    An off-by-one here would silently discard legitimate wins on the last tick.
    """
    worker = _worker([(100, ENV_STEP_LIMIT, True)], monkeypatch)
    _obs, reward, _done, info = worker.step('focus on plant')

    assert info['simulator_truncated'] is False
    assert info['won'] is True
    assert reward == MAX_EPISODE_REWARD


def test_reported_metric_names_survive_verls_success_rate_filter():
    """Every sciworld episode metric key must contain ``success_rate``.

    verl only forwards metrics whose key contains that substring -- see
    ``metric_utils.py`` (``if "success_rate" in k``) and the matching test in
    ``ray_trainer``'s validation path.  A key without it is dropped *silently*: the
    run trains fine and the metric simply never appears in the log.  That already
    happened once to the truncation metric, which is the one metric whose whole job
    is to make the reward-hacking route visible, so pin the names.  (It is also why
    ``sciworld_task_score`` carries its odd "(not success_rate)" suffix.)
    """
    from agent_system.environments.env_manager import SciWorldEnvironmentManager

    keys = []

    class _Recorder(dict):
        def __missing__(self, key):
            keys.append(key)
            value = self[key] = []
            return value

    info = {'won': True, 'task_score': 1.0, 'strict_won': True, 'rlvmr_won': True,
            'simulator_completed': True, 'simulator_truncated': False}
    batch = [[{'active_masks': True}]]
    success = _Recorder()
    SciWorldEnvironmentManager._process_batch(
        None, 0, batch, [[info]], success)

    assert keys, 'no metric was recorded at all'
    for key in keys:
        assert 'success_rate' in key, (
            f'metric {key!r} lacks the "success_rate" substring and will be dropped '
            f'silently by verl; see metric_utils.py'
        )
