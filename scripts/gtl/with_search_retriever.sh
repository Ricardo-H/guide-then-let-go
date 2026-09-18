#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../gtl_env.sh
source "${ROOT}/scripts/gtl_env.sh"

if [[ $# -eq 0 ]]; then
  printf 'usage: %s command [args...]\n' "$0" >&2
  exit 2
fi

allow_args=()
if [[ "${GTL_ALLOW_EXTERNAL_ASSETS:-0}" == 1 ]]; then
  allow_args+=(--allow-external-assets)
fi
"${GTL_ENV}/bin/python" -m gtl_runner.assets --root "${GTL_ROOT}" "${allow_args[@]}"
test -x "${SEARCH_RETRIEVER_ENV}/bin/python" || {
  printf 'Missing Search retriever environment: %s\n' "${SEARCH_RETRIEVER_ENV}" >&2
  exit 1
}

SEARCH_RETRIEVER_HOST=${SEARCH_RETRIEVER_HOST:-127.0.0.1}
SEARCH_RETRIEVER_PORT=${SEARCH_RETRIEVER_PORT:-8000}
SEARCH_RETRIEVER_FAISS_GPU=${SEARCH_RETRIEVER_FAISS_GPU:-1}
SEARCH_RETRIEVER_START_TIMEOUT=${SEARCH_RETRIEVER_START_TIMEOUT:-300}
SEARCH_URL=${SEARCH_URL:-http://${SEARCH_RETRIEVER_HOST}:${SEARCH_RETRIEVER_PORT}/retrieve}
export SEARCH_URL

run_dir="${GTL_LOG_ROOT}/search-retriever/$(date +%Y%m%d-%H%M%S)-$$"
mkdir -p "${run_dir}"
printf '%q ' "${SEARCH_RETRIEVER_ENV}/bin/python" \
  "${GTL_ROOT}/services/search_retriever/retrieval_server.py" \
  --index_path "${SEARCH_RETRIEVER_INDEX}" \
  --corpus_path "${SEARCH_RETRIEVER_CORPUS}" \
  --topk 3 --retriever_name e5 \
  --retriever_model "${SEARCH_RETRIEVER_MODEL}" \
  --port "${SEARCH_RETRIEVER_PORT}" > "${run_dir}/ARGV.txt"
if [[ "${SEARCH_RETRIEVER_FAISS_GPU}" == 1 ]]; then
  printf '%q ' --faiss_gpu >> "${run_dir}/ARGV.txt"
fi
printf '\n' >> "${run_dir}/ARGV.txt"

retriever_cmd=(
  "${SEARCH_RETRIEVER_ENV}/bin/python"
  "${GTL_ROOT}/services/search_retriever/retrieval_server.py"
  --index_path "${SEARCH_R1_DATA}/e5_Flat.index"
  --corpus_path "${SEARCH_R1_DATA}/wiki-18.jsonl"
  --topk 3
  --retriever_name e5
  --retriever_model "${SEARCH_RETRIEVER_MODEL}"
  --port "${SEARCH_RETRIEVER_PORT}"
)
if [[ "${SEARCH_RETRIEVER_FAISS_GPU}" == 1 ]]; then
  retriever_cmd+=(--faiss_gpu)
fi

"${retriever_cmd[@]}" > "${run_dir}/server.log" 2>&1 &
retriever_pid=$!
printf '%s\n' "${retriever_pid}" > "${run_dir}/PID"
printf '%s\n' "${SEARCH_URL}" > "${run_dir}/URL"

cleanup() {
  if kill -0 "${retriever_pid}" 2>/dev/null; then
    kill "${retriever_pid}"
    wait "${retriever_pid}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

start=$SECONDS
while true; do
  if ! kill -0 "${retriever_pid}" 2>/dev/null; then
    wait "${retriever_pid}" || rc=$?
    printf 'Search retriever exited before readiness (rc=%s); log: %s\n' "${rc:-0}" "${run_dir}/server.log" >&2
    exit "${rc:-1}"
  fi
  if "${GTL_ENV}/bin/python" - "${SEARCH_URL}" <<'PY'
import json
import sys
import urllib.request

request = urllib.request.Request(
    sys.argv[1],
    data=b'{"query":"health check","topk":1,"return_scores":false}',
    headers={"Content-Type": "application/json"},
    method="POST",
)
try:
    with urllib.request.urlopen(request, timeout=5) as response:
        payload = json.loads(response.read())
except Exception:
    raise SystemExit(1)
raise SystemExit(0 if isinstance(payload.get("result"), list) else 1)
PY
  then
    break
  fi
  if (( SECONDS - start >= SEARCH_RETRIEVER_START_TIMEOUT )); then
    printf 'Search retriever did not become healthy within %ss; log: %s\n' \
      "${SEARCH_RETRIEVER_START_TIMEOUT}" "${run_dir}/server.log" >&2
    exit 1
  fi
  sleep 2
done

printf 'Search retriever ready: url=%s pid=%s log=%s\n' \
  "${SEARCH_URL}" "${retriever_pid}" "${run_dir}/server.log"
"$@"
