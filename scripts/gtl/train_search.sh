#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../gtl_env.sh
source "${ROOT}/scripts/gtl_env.sh"
exec "${SEARCH_TRAIN_ENV}/bin/python" -m gtl_runner.cli train --dataset search "$@"
