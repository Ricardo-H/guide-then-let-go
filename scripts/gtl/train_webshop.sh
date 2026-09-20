#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../gtl_env.sh
source "${ROOT}/scripts/gtl_env.sh"
gtl_require_env "${WEBSHOP_ENV}" webshop
exec "${WEBSHOP_ENV}/bin/python" -m gtl_runner.cli train --dataset webshop "$@"
