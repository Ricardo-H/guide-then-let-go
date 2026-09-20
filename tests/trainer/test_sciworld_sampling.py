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
"""Guard the two ScienceWorld variation samplers against each other.

Our own sampler draws one ``(task_id, variation)`` per GRPO group and repeats it
across the group, WITHOUT replacement.  RLVMR's draws one per worker from an
independent Python-``random`` stream seeded ``seed + worker_index``, hence WITH
replacement and with no group semantics at all.  Both have to exist: training needs
ours (a group-relative advantage needs the group to share a task, and every measured
``p_T`` is against our variation ordering), while an eval that claims comparability
with RLVMR's Table 1 needs theirs, because the two samplers over the two index
orderings score almost disjoint subsamples of the same pool -- measured 9/128 overlap
on L0 test.

These tests need no JVM and no Ray: the reconstruction is a pure function, which is
why it lives outside ``SciWorldEnvs``.
"""

import json
import random
from pathlib import Path

import pytest

from agent_system.environments.env_package.sciworld.envs import (
    load_variations_idx,
    rlvmr_variation_draw,
)

IDX_DIR = (
    Path(__file__).resolve().parents[2]
    / "agent_system/environments/env_package/sciworld/variations_idx"
)

#: RLVMR's own index is not redistributed with this project (upstream license is
#: NOASSERTION); ``scripts/gtl/download_rlvmr_index.py`` fetches it on demand.
#: Everything that reproduces THEIR sample therefore skips without it.  Nothing
#: about our own sampler or our own index depends on it.
requires_rlvmr_reference = pytest.mark.skipif(
    not (IDX_DIR / "rlvmr_reference" / "L0_idx.json").exists(),
    reason="RLVMR reference index absent; fetch with "
           "'python scripts/gtl/download_rlvmr_index.py'",
)

#: ``env_manager`` builds the val env with ``config.env.seed + 1000``, matching
#: RLVMR's own ``env_manager``.  The offset is part of the sample's identity.
VAL_SEED = 1000
#: ``test_freq=5`` + ``val_before_train=True`` + 150 steps puts RLVMR's validation on
#: steps 0,5,...,150, so their step-150 reading is pass 31.
STEP150_VAL_PASS = 31

#: First five ``(task_id, variation)`` pairs of the L0-test sample RLVMR's step-150
#: validation pass scores, derived by hand from their ``sciworld/envs.py``
#: (``random.seed(seed + i)`` per worker; one ``random.choice`` at worker
#: construction, then one per reset) against their checked-in ``L0_idx.json``
#: ordering.  Golden rather than recomputed, so a refactor of
#: ``rlvmr_variation_draw`` cannot quietly redefine which exam we sit.
RLVMR_L0_STEP150_HEAD = [
    (27, 607),
    (16, 110),
    (15, 1004),
    (23, 65),
    (27, 539),
]


@pytest.fixture(scope="module")
def rlvmr_l0_test():
    if not (IDX_DIR / "rlvmr_reference" / "L0_idx.json").exists():
        pytest.skip("RLVMR reference index absent; fetch with "
                    "'python scripts/gtl/download_rlvmr_index.py'")
    return load_variations_idx(0, "test", ordering="rlvmr")


def test_module_level_random_matches_instance(rlvmr_l0_test):
    """``random.Random(s)`` must equal ``random.seed(s)`` + module-level draws.

    The whole reconstruction rests on this: RLVMR's worker reseeds the GLOBAL
    ``random`` module, and we reproduce its stream with a ``random.Random`` instance
    so 128 streams can coexist in one process.  If CPython ever decoupled the two,
    every RLVMR-protocol number would silently start scoring a different sample.
    """
    random.seed(1234)
    via_module = [random.choice(rlvmr_l0_test) for _ in range(5)]
    instance = random.Random(1234)
    assert [instance.choice(rlvmr_l0_test) for _ in range(5)] == via_module


def test_rlvmr_draw_matches_the_golden_step150_sample(rlvmr_l0_test):
    draws = rlvmr_variation_draw(VAL_SEED, 128, rlvmr_l0_test, val_pass=STEP150_VAL_PASS)
    assert len(draws) == 128
    assert draws[:5] == RLVMR_L0_STEP150_HEAD


def test_rlvmr_draw_is_with_replacement(rlvmr_l0_test):
    """Their per-worker streams are independent, so workers collide.

    128 draws yielding 122 distinct variations is not a bug to fix -- it is what
    their published number was computed over, and 'improving' it would put us back
    to scoring a different exam.  It is also why ``SciWorldEnvs`` skips its
    distinctness check in this mode.
    """
    draws = rlvmr_variation_draw(VAL_SEED, 128, rlvmr_l0_test, val_pass=STEP150_VAL_PASS)
    assert len(set(draws)) == 122


def test_rlvmr_draw_depends_on_the_pass_number(rlvmr_l0_test):
    """Every validation pass re-draws, so the pass number identifies the sample.

    Their val curve therefore moves mostly because the exam changed, which is what
    makes a best-over-31 checkpoint choice worth several points and why
    ``rlvmr_val_pass`` is configurable rather than baked in.
    """
    first = set(rlvmr_variation_draw(VAL_SEED, 128, rlvmr_l0_test, val_pass=1))
    last = set(rlvmr_variation_draw(VAL_SEED, 128, rlvmr_l0_test, val_pass=STEP150_VAL_PASS))
    assert len(first & last) == 8


@requires_rlvmr_reference
def test_rlvmr_draw_depends_on_the_index_ordering():
    """Same seed, same pass, same pair SET, different ordering -> different exam.

    This is the failure that made our 0.1328 look like it was 8 points below RLVMR's
    21.1 when the two numbers had 9 of 128 questions in common.
    """
    theirs = load_variations_idx(0, "test", ordering="rlvmr")
    ours = load_variations_idx(0, "test")
    assert {tuple(x) for x in ours} == {tuple(x) for x in theirs}
    on_theirs = set(rlvmr_variation_draw(VAL_SEED, 128, theirs, val_pass=STEP150_VAL_PASS))
    on_ours = set(rlvmr_variation_draw(VAL_SEED, 128, ours, val_pass=STEP150_VAL_PASS))
    assert len(on_theirs & on_ours) < 32, (
        "the two orderings now agree closely; if the index was regenerated into "
        "RLVMR's order, ordering='rlvmr' is a no-op and p_T has shifted"
    )


def test_rlvmr_draw_rejects_a_zero_or_negative_pass(rlvmr_l0_test):
    """``val_pass`` is 1-based: pass 1 is ``val_before_train``, not "no passes yet"."""
    for bad in (0, -1):
        with pytest.raises(ValueError, match="1-based"):
            rlvmr_variation_draw(VAL_SEED, 4, rlvmr_l0_test, val_pass=bad)


def test_rlvmr_draw_rejects_an_empty_pool():
    with pytest.raises(ValueError, match="non-empty pool"):
        rlvmr_variation_draw(VAL_SEED, 4, [], val_pass=1)


@requires_rlvmr_reference
def test_load_variations_idx_ordering_selects_the_reference_copy():
    """``ordering='rlvmr'`` must return their list verbatim, order included."""
    for level in ("L0", "L1", "L2"):
        generalization_level = int(level[1:])
        with open(IDX_DIR / "rlvmr_reference" / f"{level}_idx.json") as handle:
            theirs = json.load(handle)
        with open(IDX_DIR / f"{level}_idx.json") as handle:
            ours = json.load(handle)
        for split in ("train", "test"):
            assert (
                load_variations_idx(generalization_level, split, ordering="rlvmr")
                == theirs[split]
            )
            assert load_variations_idx(generalization_level, split) == ours[split]


def test_load_variations_idx_rejects_unknown_ordering():
    with pytest.raises(ValueError, match="ordering must be"):
        load_variations_idx(0, "test", ordering="theirs")


# ---------------------------------------------------------------------------
# SciWorldEnvs wiring.  Ray is stubbed because the only thing under test is which
# variations reset() hands out -- a real instantiation would boot 128 JVMs.
# ---------------------------------------------------------------------------


class _FakeRemote:
    """Stands in for a Ray actor handle, recording which variation it was reset to.

    Ray exposes each actor method as ``handle.method.remote(...)``, so the stubs have
    to be objects carrying a ``remote`` attribute rather than plain functions.
    """

    class _Method:
        def __init__(self, fn):
            self.remote = fn

    def __init__(self, dispatched):
        self._dispatched = dispatched
        self.reset = self._Method(self._reset)
        self.close = self._Method(lambda: None)

    def _reset(self, task_id, variation):
        self._dispatched.append((int(task_id), int(variation)))
        return ("obs", {"available_actions": "", "possible_actions": []})


def _envs_with_stubbed_ray(monkeypatch, *, pool, group_n, is_train, **env_kwargs):
    from agent_system.environments.env_package.sciworld import envs as envs_module

    dispatched = []

    class _FakeRay:
        @staticmethod
        def is_initialized():
            return True

        @staticmethod
        def remote(**_kwargs):
            def decorate(_cls):
                class _Factory:
                    @staticmethod
                    def remote(*_a, **_k):
                        return _FakeRemote(dispatched)

                return _Factory

            return decorate

        @staticmethod
        def get(values):
            return values

        @staticmethod
        def kill(_worker):
            return None

    monkeypatch.setattr(envs_module, "ray", _FakeRay)
    envs = envs_module.SciWorldEnvs(
        seed=VAL_SEED,
        env_num=128 // group_n,
        group_n=group_n,
        resources_per_worker={},
        is_train=is_train,
        env_kwargs=dict(env_kwargs, variations_idx=pool),
    )
    return envs, dispatched


def test_envs_reset_hands_out_the_rlvmr_sample(monkeypatch, rlvmr_l0_test):
    envs, dispatched = _envs_with_stubbed_ray(
        monkeypatch,
        pool=rlvmr_l0_test,
        group_n=1,
        is_train=False,
        rlvmr_sampling=True,
        rlvmr_val_pass=STEP150_VAL_PASS,
    )
    envs.reset()
    # The episodes actually dispatched to the workers, not just the precomputed list.
    assert dispatched[:5] == RLVMR_L0_STEP150_HEAD
    assert len(dispatched) == 128


def test_envs_refuse_rlvmr_sampling_with_groups(monkeypatch, rlvmr_l0_test):
    """A training-shaped env must not be able to turn this on.

    Their draw is per worker, so each of a group's rollouts would start on a
    different task and the group-relative advantage would silently become a
    cross-task baseline -- the exact defect we chose not to inherit.
    """
    with pytest.raises(ValueError, match="eval-only"):
        _envs_with_stubbed_ray(
            monkeypatch, pool=rlvmr_l0_test, group_n=8, is_train=True, rlvmr_sampling=True,
        )


def test_envs_keep_the_distinctness_check_only_for_our_own_sampler(monkeypatch):
    """Ours promises distinct episodes per step; theirs draws with replacement."""
    tiny = [[0, i] for i in range(16)]
    with pytest.raises(ValueError, match="episodes within a step must be distinct"):
        _envs_with_stubbed_ray(monkeypatch, pool=tiny, group_n=1, is_train=False)
    envs, _ = _envs_with_stubbed_ray(
        monkeypatch, pool=tiny, group_n=1, is_train=False,
        rlvmr_sampling=True, rlvmr_val_pass=1,
    )
    assert len(envs._rlvmr_draws) == 128


def test_envs_refuse_a_second_reset_under_rlvmr_sampling(monkeypatch, rlvmr_l0_test):
    """Reproducing one named pass means one batch; microbatching would duplicate it."""
    envs, _ = _envs_with_stubbed_ray(
        monkeypatch,
        pool=rlvmr_l0_test,
        group_n=1,
        is_train=False,
        rlvmr_sampling=True,
        rlvmr_val_pass=STEP150_VAL_PASS,
    )
    envs.reset()
    with pytest.raises(RuntimeError, match="single batch"):
        envs.reset()


def test_envs_own_sampler_repeats_one_variation_across_each_group(monkeypatch):
    """The property their sciworld wrapper lacks, and the reason we keep ours.

    A GRPO group's members must share a task or the group mean/std is a cross-task
    baseline rather than a per-task one.
    """
    pool = [[t, 0] for t in range(64)]
    envs, dispatched = _envs_with_stubbed_ray(
        monkeypatch, pool=pool, group_n=8, is_train=True,
    )
    envs.reset()
    assert len(dispatched) == 128
    groups = [dispatched[g * 8:(g + 1) * 8] for g in range(16)]
    assert all(len(set(group)) == 1 for group in groups)
    # ...and distinct across groups: our draw is without replacement.
    assert len({group[0] for group in groups}) == 16
