#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../gtl_env.sh
source "${ROOT}/scripts/gtl_env.sh"
gtl_require_env "${SCIWORLD_ENV}" sciworld
exec "${SCIWORLD_ENV}/bin/python" -m gtl_runner.cli train --dataset sciworld "$@"
