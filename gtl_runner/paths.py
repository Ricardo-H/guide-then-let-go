"""Python-side reader for the persistent GTL workspace layout.

``scripts/gtl_env.sh`` is the single source of truth: it exports every root
below as an environment variable and creates the directories.  This module is
the Python half of that contract -- it reads the same variables with the same
defaults, so a process that inherits a sourced environment and one launched
bare resolve to the same paths.

Import the constants rather than calling ``os.environ.get`` inline.  Before
this module existed the runner read ``GTL_ROOT`` and ``GTL_CHECKPOINT_ROOT``
but hardcoded ``GTL_ROOT / "evaluations"``, ``/ "logs"`` and
``/ "trajectories"``, so the ``GTL_EVALUATION_ROOT`` / ``GTL_LOG_ROOT`` /
``GTL_TRAJECTORY_ROOT`` exports had no effect on Python at all.  The defaults
here match what the shell exports, so behaviour is unchanged when the variables
are unset or set to their defaults, and overrides now actually take.

Credentials are deliberately absent.  ``WANDB_API_KEY`` and friends live in
``.secrets/wandb.env`` (git-ignored) and are sourced by ``gtl_env.sh``; they
reach Python through the environment and are never read or re-exported here.
"""

from __future__ import annotations

import os
from pathlib import Path


def _path(var: str, default: Path) -> Path:
    return Path(os.environ.get(var) or default).resolve()


# Infer the repository root from this file's location. paths.py lives at
# <repo-root>/gtl_runner/paths.py, so the repo root is two parents up.
_REPO_ROOT = Path(__file__).resolve().parent.parent

GTL_ROOT = _path("GTL_ROOT", _REPO_ROOT)

DATA_ROOT = _path("GTL_DATA_ROOT", GTL_ROOT / "data")
MODEL_ROOT = _path("GTL_MODEL_ROOT", GTL_ROOT / "models")

# Checkpoints get their own root because they dwarf every other output by two
# orders of magnitude: one 14B run at save_freq=10 is ~2.5 TB (15 x ~166 GB),
# while its logs and trajectories together stay under a gigabyte.  Set
# ``GTL_CHECKPOINT_ROOT`` (see ``scripts/gtl_env.sh``) to a filesystem that can
# absorb that before launching anything past 7B.  Logs, trajectories and
# evaluations stay under GTL_ROOT: they are small, and keeping them next to the
# code is what makes ``logs/<id>/run.log`` greppable from the checkout.
#
# Both roots stay live: new runs write to CKPT_ROOT, while checkpoints written
# before the root was split keep being read from ``${GTL_ROOT}/checkpoints`` --
# ``--resume`` falls back to LEGACY_CKPT_ROOT when it finds nothing under
# CKPT_ROOT, so an existing tree does not have to be moved.
LEGACY_CKPT_ROOT = GTL_ROOT / "checkpoints"
CKPT_ROOT = _path("GTL_CHECKPOINT_ROOT", LEGACY_CKPT_ROOT)

EVALUATION_ROOT = _path("GTL_EVALUATION_ROOT", GTL_ROOT / "evaluations")
TRAJECTORY_ROOT = _path("GTL_TRAJECTORY_ROOT", GTL_ROOT / "trajectories")
LOG_ROOT = _path("GTL_LOG_ROOT", GTL_ROOT / "logs")
WANDB_DIR = _path("WANDB_DIR", GTL_ROOT / "wandb")

__all__ = [
    "GTL_ROOT",
    "GTL_ROOT",
    "DATA_ROOT",
    "MODEL_ROOT",
    "LEGACY_CKPT_ROOT",
    "CKPT_ROOT",
    "EVALUATION_ROOT",
    "TRAJECTORY_ROOT",
    "LOG_ROOT",
    "WANDB_DIR",
]
