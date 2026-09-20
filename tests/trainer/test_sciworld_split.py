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
"""Guard the ScienceWorld split against the RLVMR partition it claims to match.

These tests read only JSON, so they need neither a JVM nor the scienceworld
wheel.  The expensive jar-derived check is
``gen_variations_idx.py --check --against-rlvmr``; this file keeps the paper's
claim ("our ScienceWorld split is RLVMR's") from silently rotting when the index
is regenerated on a machine where nobody runs that.
"""

import json
from pathlib import Path

import pytest

from agent_system.environments.env_package.sciworld.gen_variations_idx import (
    EXCLUDED_TASKS,
    L2_TEST_TASKS,
    L2_TRAIN_TASKS,
    LEVELS,
)

IDX_DIR = (
    Path(__file__).resolve().parents[2]
    / "agent_system/environments/env_package/sciworld/variations_idx"
)

#: RLVMR's own index is not redistributed here (upstream license is NOASSERTION);
#: fetch it with ``scripts/gtl/download_rlvmr_index.py``.  Only the tests that
#: compare against THEIR copy need it.
requires_rlvmr_reference = pytest.mark.skipif(
    not (IDX_DIR / "rlvmr_reference" / "L0_idx.json").exists(),
    reason="RLVMR reference index absent; fetch with "
           "'python scripts/gtl/download_rlvmr_index.py'",
)

# RLVMR's published pair counts, per rlvmr_reference/README.md.  L0 and L1 share a
# train set; L2's is a disjoint 19-task subset.
EXPECTED_COUNTS = {
    "L0": (3322, 1661),
    "L1": (3322, 1684),
    "L2": (2242, 549),
}


def _load(level):
    with open(IDX_DIR / f"{level}_idx.json") as handle:
        return json.load(handle)


def _pairs(rows):
    return {(int(t), int(v)) for t, v in rows}


def _list(rows):
    """Order-preserving counterpart of :func:`_pairs`."""
    return [(int(t), int(v)) for t, v in rows]


@pytest.mark.parametrize("level", LEVELS)
@requires_rlvmr_reference
def test_split_matches_rlvmr_reference(level):
    """Every level must be the same (task_id, variation) set RLVMR uses.

    Set equality, not byte equality: JSON ordering carries no meaning, whereas
    the pair set is exactly what determines comparability of the numbers.
    """
    ours = _load(level)
    with open(IDX_DIR / "rlvmr_reference" / f"{level}_idx.json") as handle:
        theirs = json.load(handle)
    for split in ("train", "test"):
        assert _pairs(ours[split]) == _pairs(theirs[split]), (
            f"{level}.{split} diverged from the RLVMR reference; regenerate with "
            f"gen_variations_idx.py and re-run --against-rlvmr"
        )


@pytest.mark.parametrize("level", LEVELS)
def test_split_pair_counts(level):
    payload = _load(level)
    assert (len(payload["train"]), len(payload["test"])) == EXPECTED_COUNTS[level]


@pytest.mark.parametrize("level", LEVELS)
@requires_rlvmr_reference
def test_index_sets_match_but_order_differs(level):
    """Pin the ordering divergence, because sampling reads this list by POSITION.

    ``test_split_matches_rlvmr_reference`` above only claims set equality, which is
    the right claim for "our split is theirs" -- but it made a second, unstated
    difference invisible for a long time: our jar-derived ordering is not theirs, and
    ``SciWorldEnvs.reset`` draws ``variations_idx[i]``, so one seed over the two
    orderings evaluates two almost disjoint subsamples (7/128 overlap on L0 test).
    That is why ``load_variations_idx`` has an ``ordering`` argument at all.

    Asserting order INequality looks odd, but the alternative is worse: if someone
    regenerates the index into their order, RLVMR-protocol eval silently becomes a
    no-op while every training-side ``p_T`` shifts under it. Then this test should
    fail and be deleted deliberately, not pass by accident.
    """
    ours = _load(level)
    with open(IDX_DIR / "rlvmr_reference" / f"{level}_idx.json") as handle:
        theirs = json.load(handle)
    for split in ("train", "test"):
        assert _pairs(ours[split]) == _pairs(theirs[split])
        assert _list(ours[split]) != _list(theirs[split]), (
            f"{level}.{split} now matches RLVMR's ORDER too. That makes "
            f"load_variations_idx(ordering=...) a no-op and shifts every "
            f"training-side draw; confirm p_T is re-measured before deleting this."
        )


def test_l0_and_l1_share_one_train_set():
    """L0 and L1 differ only in which held-out variations they evaluate on."""
    assert _load("L0")["train"] == _load("L1")["train"]


def test_l2_is_task_level_holdout():
    """L2's train and test task sets must be disjoint, and its train set must
    differ from L0/L1's -- env_manager has to load ``train`` from the same level
    it evaluates, or L2 trains on its own held-out tasks."""
    payload = _load("L2")
    train_tasks = {t for t, _ in payload["train"]}
    test_tasks = {t for t, _ in payload["test"]}
    assert train_tasks & test_tasks == set()
    assert len(train_tasks) == len(L2_TRAIN_TASKS) == 19
    assert len(test_tasks) == len(L2_TEST_TASKS) == 10
    assert _pairs(payload["train"]) != _pairs(_load("L0")["train"])


def test_excluded_task_absent_everywhere():
    """``use-thermometer`` is absent from RLVMR's index, so it must be absent
    from ours -- otherwise our task set is a superset of every published number
    we compare against."""
    assert EXCLUDED_TASKS == ("use-thermometer",)
    # 29 kept tasks, contiguous ids 0..28, because the excluded one sorts last.
    for level in ("L0", "L1"):
        payload = _load(level)
        for split in ("train", "test"):
            assert {t for t, _ in payload[split]} == set(range(29))
