#!/usr/bin/env python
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
"""Generate the ScienceWorld (task_id, variation) split index from the jar.

The index files this writes are the authoritative definition of the ScienceWorld
train/eval partition used by ``env_package/sciworld/envs.py``.  They reproduce
**RLVMR's** partition (see ``variations_idx/rlvmr_reference/README.md``) so our
ScienceWorld numbers are directly comparable to the Qwen-1.5B/7B GRPO and GiGPO
baselines in RLVMR's Table 1.  Unlike RLVMR -- which checks the index in as an
opaque blob -- we derive it from the installed jar's own per-task variation split
(``get_variations_train/dev/test``), so it is reproducible from the pinned package
version, and ``--against-rlvmr`` proves the two agree.

Three generalisation levels are emitted, following RLVMR's L0/L1/L2 scheme (which
it in turn adapted from verl-agent's ALFWorld levels):

* ``L0_idx.json`` -- ``train`` = jar train variations, ``test`` = jar **dev**
  variations.  Seen tasks, held-out variations: the in-distribution eval.
* ``L1_idx.json`` -- ``train`` identical to L0's, ``test`` = jar **test**
  variations.  Seen tasks, unseen variations: the out-of-distribution eval.
* ``L2_idx.json`` -- ``train`` and ``test`` are **disjoint task sets**
  (19 vs 10 tasks).  Unseen tasks: the hardest generalisation split.  Note that
  L2's train set is *not* L0/L1's, so callers must load ``train`` from the same
  level they evaluate.

``task_id`` indexes ``ScienceWorldEnv.get_task_names()``, a stable alphabetically
sorted list of all 30 tasks.  Tasks are selected and excluded by *name* here, then
converted to ids, so a future ``scienceworld`` release that inserts a task cannot
silently repartition the split.

Usage::

    ./conda-envs/alfworld/bin/python \
        agent_system/environments/env_package/sciworld/gen_variations_idx.py

``--check`` verifies the on-disk files against the jar without rewriting them
(useful after a ``scienceworld`` version bump).  ``--against-rlvmr`` additionally
verifies them against RLVMR's reference index, which is not shipped here -- fetch
it first with ``scripts/gtl/download_rlvmr_index.py``.
"""

import argparse
import json
import os
import sys

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'variations_idx')
RLVMR_REF_DIR = os.path.join(OUT_DIR, 'rlvmr_reference')

# ``use-thermometer`` is absent from all three of RLVMR's index files, so it is
# excluded here too: keeping it would add 270 train / 135 dev / 135 test pairs and
# make our task set a superset of every published number we want to compare with.
# RLVMR does not say why it drops this one task.
EXCLUDED_TASKS = ('use-thermometer',)

# L2 holds out whole tasks rather than variations.  These two lists are RLVMR's
# partition, recovered from ``rlvmr_reference/L2_idx.json`` and stored by name.
# Every held-out task is the harder "unknown / unnamed / tertiary / second"
# variant of its science topic, matching RLVMR's description of reserving the
# final task type of each topic for unseen evaluation.
L2_TRAIN_TASKS = (
    'boil',
    'chemistry-mix',
    'chemistry-mix-paint-secondary-color',
    'find-animal',
    'find-living-thing',
    'find-non-living-thing',
    'freeze',
    'grow-fruit',
    'identify-life-stages-1',
    'inclined-plane-determine-angle',
    'inclined-plane-friction-named-surfaces',
    'lifespan-longest-lived',
    'lifespan-shortest-lived',
    'measure-melting-point-known-substance',
    'melt',
    'mendelian-genetics-known-plant',
    'power-component',
    'power-component-renewable-vs-nonrenewable-energy',
    'test-conductivity',
)
L2_TEST_TASKS = (
    'change-the-state-of-matter-of',
    'chemistry-mix-paint-tertiary-color',
    'find-plant',
    'grow-plant',
    'identify-life-stages-2',
    'inclined-plane-friction-unnamed-surfaces',
    'lifespan-longest-lived-then-shortest-lived',
    'measure-melting-point-unknown-substance',
    'mendelian-genetics-unknown-plant',
    'test-conductivity-of-unknown-substances',
)

LEVELS = ('L0', 'L1', 'L2')


def build_index():
    """Return ``({'L0': {...}, 'L1': {...}, 'L2': {...}}, task_names)`` from the jar."""
    from scienceworld import ScienceWorldEnv

    env = ScienceWorldEnv(None, None, envStepLimit=30)
    try:
        task_names = env.get_task_names()
        ids = {name: idx for idx, name in enumerate(task_names)}

        # Fail loudly rather than silently emitting a different split if the jar's
        # task inventory ever stops matching the names hardcoded above.
        missing = sorted(
            set(EXCLUDED_TASKS + L2_TRAIN_TASKS + L2_TEST_TASKS) - set(ids)
        )
        if missing:
            raise RuntimeError(
                f"jar does not expose these task names: {missing}. The installed "
                f"scienceworld version renamed or removed them; reconcile "
                f"EXCLUDED_TASKS / L2_*_TASKS against get_task_names() before "
                f"regenerating."
            )
        overlap = sorted(set(L2_TRAIN_TASKS) & set(L2_TEST_TASKS))
        if overlap:
            raise RuntimeError(f"L2 train and test tasks overlap: {overlap}")

        # ``load`` is required before the variation lists are populated; the
        # variation split is a property of the task, not of the simplification
        # string, so the value passed here does not affect the output.
        variations = {}
        for task_name in task_names:
            env.load(task_name, 0, '')
            variations[task_name] = (
                list(env.get_variations_train()),
                list(env.get_variations_dev()),
                list(env.get_variations_test()),
            )
    finally:
        env.close()

    def pairs(task_subset, which):
        return [
            [ids[name], v]
            for name in task_names
            if name in task_subset
            for v in variations[name][which]
        ]

    kept = set(task_names) - set(EXCLUDED_TASKS)
    train, dev, test = pairs(kept, 0), pairs(kept, 1), pairs(kept, 2)

    index = {
        'L0': {'train': train, 'test': dev},
        'L1': {'train': train, 'test': test},
        # L2 trains on 19 tasks and evaluates on the 10 it never saw.
        'L2': {
            'train': pairs(set(L2_TRAIN_TASKS), 0),
            'test': pairs(set(L2_TEST_TASKS), 2),
        },
    }
    return index, task_names


def _as_pair_set(rows):
    return {(int(t), int(v)) for t, v in rows}


def _as_pair_list(rows):
    """Order-preserving counterpart of :func:`_as_pair_set`."""
    return [(int(t), int(v)) for t, v in rows]


def check_against_rlvmr(index):
    """Compare each level against RLVMR's reference index (fetched, not vendored).

    Set equality is the claim we make in the paper, and it is what decides
    pass/fail here.  Ordering is reported but never fails, because the two
    orderings differ by design: we derive ours from the jar (reproducible from the
    pinned wheel) while theirs is a checked-in blob.

    Ordering is reported rather than ignored because it is NOT cosmetic.
    ``SciWorldEnvs.reset`` draws by *position* into this list, so the same seed over
    two orderings selects two almost disjoint subsamples -- 7/128 overlap on L0
    test.  That is why a Table 1 comparison has to read the reference ordering (see
    ``load_variations_idx(..., ordering='rlvmr')``), and it cost real confusion
    once: a set-only check made this invisible while two "identical" protocols were
    scoring different exams.
    """
    failed = False
    for level in LEVELS:
        ref_path = os.path.join(RLVMR_REF_DIR, f'{level}_idx.json')
        if not os.path.exists(ref_path):
            print(f'{level}: MISSING RLVMR reference {ref_path}')
            failed = True
            continue
        with open(ref_path) as handle:
            reference = json.load(handle)
        order_differs = []
        for split in ('train', 'test'):
            ours = _as_pair_set(index[level][split])
            theirs = _as_pair_set(reference[split])
            if ours != theirs:
                print(f'{level}.{split}: DIFFERS FROM RLVMR '
                      f'(+{len(ours - theirs)} ours-only, '
                      f'-{len(theirs - ours)} rlvmr-only)')
                failed = True
            elif _as_pair_list(index[level][split]) != _as_pair_list(reference[split]):
                order_differs.append(split)
        if not failed:
            print(f'{level}: matches RLVMR reference '
                  f'({len(index[level]["train"])} train / '
                  f'{len(index[level]["test"])} test pairs)')
            if order_differs:
                print(f'{level}: note -- same pairs, DIFFERENT ORDER in '
                      f'{"/".join(order_differs)}. Expected: ours comes from the jar, '
                      f'theirs is checked in. Position-based sampling means an eval '
                      f'that must match RLVMR item-for-item has to load the reference '
                      f'ordering (load_variations_idx(..., ordering="rlvmr")).')
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true',
                        help='verify the existing files instead of rewriting them')
    parser.add_argument('--against-rlvmr', action='store_true',
                        help='also verify the split matches RLVMR’s fetched '
                             'reference index (implies --check)')
    args = parser.parse_args()
    check_only = args.check or args.against_rlvmr

    index, task_names = build_index()
    kept = len(task_names) - len(EXCLUDED_TASKS)
    print(f'jar exposes {len(task_names)} tasks; using {kept} '
          f'(excluded: {", ".join(EXCLUDED_TASKS)})')

    failed = False
    for level in LEVELS:
        payload = index[level]
        path = os.path.join(OUT_DIR, f'{level}_idx.json')
        if check_only:
            if not os.path.exists(path):
                print(f'{level}: MISSING {path}')
                failed = True
                continue
            with open(path) as handle:
                on_disk = json.load(handle)
            level_ok = True
            for split in ('train', 'test'):
                if on_disk.get(split) != payload[split]:
                    print(f'{level}.{split}: MISMATCH '
                          f'(on disk {len(on_disk.get(split, []))} pairs, '
                          f'jar {len(payload[split])} pairs)')
                    failed = True
                    level_ok = False
            if level_ok:
                print(f'{level}: OK ({len(payload["train"])} train / '
                      f'{len(payload["test"])} test pairs)')
        else:
            os.makedirs(OUT_DIR, exist_ok=True)
            with open(path, 'w') as handle:
                json.dump(payload, handle)
            print(f'wrote {path}: {len(payload["train"])} train / '
                  f'{len(payload["test"])} test pairs')

    if args.against_rlvmr:
        failed = check_against_rlvmr(index) or failed

    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
