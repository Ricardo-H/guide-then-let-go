#!/usr/bin/env bash
# Merge one finished training run's checkpoint and evaluate it, as a single
# queueable command.
#
# An unattended scheduler hands a host one argv and waits for the process to go
# away, so anything an unattended evaluation needs must live inside that one
# argv.  Evaluation needs two steps, not one: a training run leaves
# `global_step_N/actor/model_world_size_8_rank_*.pt` (sharded FSDP), while
# `gtl_runner.cli eval` refuses anything that is not a merged HF directory --
# `_is_merged_hf_checkpoint` is checked in preflight, and preflight only runs
# under `--execute`, so a dry run will happily print a command that cannot
# actually load its own checkpoint.  Merging here keeps that failure out of the
# queue.
#
# The merge is idempotent: an existing `hf_merged` with weights is reused.  That
# matters because a re-queued or restarted eval must not spend ten minutes
# re-writing 28 GB it already has, and because the merged directory is the thing
# every downstream eval and paper table points at.
#
# Usage:
#   eval_after_train.sh --dataset alfworld --method global-2 \
#     --student <path> --teacher <path> \
#     --train-ckpt <.../global_step_150> --run-id <eval-run-id> [extra eval args]
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
# shellcheck source=../gtl_env.sh
source "${ROOT}/scripts/gtl_env.sh"

DATASET="" METHOD="" STUDENT="" TEACHER="" TRAIN_CKPT="" RUN_ID=""
EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DATASET="$2"; shift 2;;
    --method) METHOD="$2"; shift 2;;
    --student) STUDENT="$2"; shift 2;;
    --teacher) TEACHER="$2"; shift 2;;
    --train-ckpt) TRAIN_CKPT="$2"; shift 2;;
    --run-id) RUN_ID="$2"; shift 2;;
    *) EXTRA+=("$1"); shift;;
  esac
done
for required in DATASET METHOD STUDENT TRAIN_CKPT RUN_ID; do
  if [[ -z "${!required}" ]]; then
    flag="--$(echo "$required" | tr 'A-Z_' 'a-z-')"
    echo "missing ${flag}" >&2
    exit 2
  fi
done

case "$DATASET" in
  alfworld) gtl_require_env "${ALFWORLD_ENV}" gtl;      PY="${ALFWORLD_ENV}/bin/python";;
  webshop)  gtl_require_env "${WEBSHOP_ENV}" webshop;   PY="${WEBSHOP_ENV}/bin/python";;
  sciworld) gtl_require_env "${SCIWORLD_ENV}" sciworld; PY="${SCIWORLD_ENV}/bin/python";;
  *) echo "unsupported dataset: $DATASET" >&2; exit 2;;
esac

FSDP_ACTOR="${TRAIN_CKPT}/actor"
MERGED="${TRAIN_CKPT}/hf_merged"

echo "=== $(date -Is) eval_after_train ${RUN_ID} ==="
echo "    dataset=${DATASET} method=${METHOD}"
echo "    train_ckpt=${TRAIN_CKPT}"

# The queue's `requires` gate should have held this job until the checkpoint
# existed; say so loudly rather than failing inside the merger if it did not.
if [[ ! -d "$FSDP_ACTOR" ]]; then
  echo "!!! FSDP actor shards not found: ${FSDP_ACTOR}" >&2
  echo "!!! the training run did not reach this checkpoint -- refusing to evaluate" >&2
  exit 3
fi

if [[ -f "${MERGED}/config.json" ]] && compgen -G "${MERGED}"/*.safetensors >/dev/null 2>&1; then
  echo "    reusing merged HF checkpoint: ${MERGED}"
else
  echo "    merging FSDP -> HF: ${FSDP_ACTOR} -> ${MERGED}"
  "$PY" scripts/model_merger.py merge \
    --backend fsdp --local_dir "$FSDP_ACTOR" --target_dir "$MERGED"
  merge_rc=$?
  if (( merge_rc != 0 )); then
    echo "!!! MERGE FAILED rc=${merge_rc} -- not evaluating" >&2
    exit "$merge_rc"
  fi
fi

TEACHER_ARGS=()
[[ -n "$TEACHER" ]] && TEACHER_ARGS=(--teacher "$TEACHER")

echo "=== $(date -Is) launching eval ${RUN_ID} ==="
"${ROOT}/scripts/gtl/eval_${DATASET}.sh" \
  --method "$METHOD" \
  --student "$STUDENT" \
  "${TEACHER_ARGS[@]}" \
  --checkpoint "$MERGED" \
  --seed 0 --gpus 8 --wandb offline \
  --allow-external-assets --execute \
  "${EXTRA[@]}"
eval_rc=$?
echo "=== $(date -Is) eval ${RUN_ID} finished rc=${eval_rc} ==="
exit "$eval_rc"
