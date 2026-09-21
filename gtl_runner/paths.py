"""Python-side reader for the persistent GTL workspace layout.

``scripts/gtl_env.sh`` is the single source of truth: it exports every root
below as an environment variable and creates the directories.  This module is
the Python half of that contract -- it reads the same variables with the same
defaults, so a process that inherits a sourced environment and one launched
bare resolve to the same paths.

Import the constants rather than calling ``os.environ.get`` inline.  The
defaults here match what the shell exports, so a process resolves the same paths
whether or not the variables are set.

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

# Checkpoints get their own root because they dwarf every other output: set
# ``GTL_CHECKPOINT_ROOT`` (see ``scripts/gtl_env.sh``) to a filesystem sized for
# them.  Logs, trajectories and evaluations stay under GTL_ROOT.
#
# Both roots stay live: new runs write to CKPT_ROOT, and ``--resume`` falls back
# to LEGACY_CKPT_ROOT when it finds nothing under CKPT_ROOT, so an existing tree
# does not have to be moved.
LEGACY_CKPT_ROOT = GTL_ROOT / "checkpoints"
CKPT_ROOT = _path("GTL_CHECKPOINT_ROOT", LEGACY_CKPT_ROOT)

EVALUATION_ROOT = _path("GTL_EVALUATION_ROOT", GTL_ROOT / "evaluations")
TRAJECTORY_ROOT = _path("GTL_TRAJECTORY_ROOT", GTL_ROOT / "trajectories")
LOG_ROOT = _path("GTL_LOG_ROOT", GTL_ROOT / "logs")
WANDB_DIR = _path("WANDB_DIR", GTL_ROOT / "wandb")

# Per-environment asset roots.  ALFWorld's come from ``alfworld-download``,
# WebShop's are a manual download plus a Lucene index built from it, so the
# preflight checks them by name rather than trusting a directory exists.
ALFWORLD_DATA = _path("ALFWORLD_DATA", DATA_ROOT / "alfworld")
WEBSHOP_DATA = _path("WEBSHOP_DATA", DATA_ROOT / "webshop")
WEBSHOP_SEARCH_ENGINE = _path("WEBSHOP_SEARCH_ENGINE", WEBSHOP_DATA / "search_engine")

__all__ = [
    "GTL_ROOT",
    "DATA_ROOT",
    "MODEL_ROOT",
    "LEGACY_CKPT_ROOT",
    "CKPT_ROOT",
    "EVALUATION_ROOT",
    "TRAJECTORY_ROOT",
    "LOG_ROOT",
    "WANDB_DIR",
    "ALFWORLD_DATA",
    "WEBSHOP_DATA",
    "WEBSHOP_SEARCH_ENGINE",
]
