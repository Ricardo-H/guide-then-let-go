#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../gtl_env.sh
source "${ROOT}/scripts/gtl_env.sh"

allow_args=()
if [[ "${GTL_ALLOW_EXTERNAL_ASSETS:-0}" == 1 ]]; then
  allow_args+=(--allow-external-assets)
fi
"${GTL_ENV}/bin/python" -m gtl_runner.assets --root "${GTL_ROOT}" "${allow_args[@]}"
test -x "${SEARCH_RETRIEVER_ENV}/bin/python" || {
  printf 'Missing Search retriever environment: %s\n' "${SEARCH_RETRIEVER_ENV}" >&2
  exit 1
}
"${GTL_ENV}/bin/python" -c 'from agent_system.environments.env_package.search import build_search_envs, search_projection; print("Search-QA package OK")'
printf 'Search-QA source and assets OK\n'
