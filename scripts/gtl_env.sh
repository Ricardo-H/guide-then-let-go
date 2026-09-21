#!/usr/bin/env bash
# Site defaults for a checkout that is also the persistent GTL workspace.

export GTL_ROOT="${GTL_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
# Dataset-facing environment namespaces. Compatibility variables remain available
# for older launchers while managed wrappers use the explicit dataset variables.
export ALFWORLD_ENV="${ALFWORLD_ENV:-${GTL_ROOT}/conda-envs/alfworld}"
# WebShop needs its own environment: it pins numpy 1.26 / gym 0.24 / spacy 3.7,
# which the trainer environment (numpy 2.x) cannot satisfy at the same time.
# Build it with `build_env.sh webshop`; it carries the same trainer stack.
export WEBSHOP_ENV="${WEBSHOP_ENV:-${GTL_ROOT}/conda-envs/webshop}"
# ScienceWorld shares the ALFWorld environment: the scienceworld wheel (which
# bundles its own jar) is installed there, and both drive the same trainer. Kept as
# its own variable so it can be split off later without touching the wrappers.
export SCIWORLD_ENV="${SCIWORLD_ENV:-${ALFWORLD_ENV}}"
export GTL_ENV="${GTL_ENV:-${ALFWORLD_ENV}}"
export GTL_WEBSHOP_ENV="${GTL_WEBSHOP_ENV:-${WEBSHOP_ENV}}"
export GTL_DATA_ROOT="${GTL_DATA_ROOT:-${GTL_ROOT}/data}"
export GTL_MODEL_ROOT="${GTL_MODEL_ROOT:-${GTL_ROOT}/models}"
export GTL_STUDENT_MODEL="${GTL_STUDENT_MODEL:-${GTL_MODEL_ROOT}/qwen2.5-1.5b-instruct}"
# Checkpoints dwarf every other output. Point GTL_CHECKPOINT_ROOT at a large
# filesystem for anything past 7B -- the default below keeps them inside the
# checkout, which is fine for small runs
# only. Logs/trajectories/evaluations stay under GTL_ROOT: they are small and
# greppable from the checkout. gtl_runner falls back to ${GTL_ROOT}/checkpoints
# when --resume finds nothing under the configured root.
export GTL_CHECKPOINT_ROOT="${GTL_CHECKPOINT_ROOT:-${GTL_ROOT}/checkpoints}"
export GTL_EVALUATION_ROOT="${GTL_EVALUATION_ROOT:-${GTL_ROOT}/evaluations}"
export GTL_TRAJECTORY_ROOT="${GTL_TRAJECTORY_ROOT:-${GTL_ROOT}/trajectories}"
export GTL_LOG_ROOT="${GTL_LOG_ROOT:-${GTL_ROOT}/logs}"
export WANDB_DIR="${WANDB_DIR:-${GTL_ROOT}/wandb}"
export HF_HOME="${HF_HOME:-${GTL_ROOT}/cache/huggingface}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${GTL_ROOT}/cache/pip}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${GTL_ROOT}/cache/torch_extensions}"
export ALFWORLD_DATA="${ALFWORLD_DATA:-${GTL_DATA_ROOT}/alfworld}"
export WEBSHOP_DATA="${WEBSHOP_DATA:-${GTL_DATA_ROOT}/webshop}"
export WEBSHOP_SEARCH_ENGINE="${WEBSHOP_SEARCH_ENGINE:-${WEBSHOP_DATA}/search_engine}"
export JAVA_HOME="${JAVA_HOME:-${GTL_ROOT}/java/jdk/java-21-openjdk-amd64}"
# Fall back to the first OpenJDK 21 installation the OS knows about when the
# bundled JDK is absent (common on a fresh reviewer machine).
if [[ ! -x "${JAVA_HOME}/bin/java" ]]; then
  for _candidate in \
      /usr/lib/jvm/java-21-openjdk-amd64 \
      /usr/lib/jvm/java-21-openjdk \
      /usr/lib/jvm/temurin-21 \
      /usr/local/lib/jvm/java-21; do
    if [[ -x "${_candidate}/bin/java" ]]; then
      export JAVA_HOME="${_candidate}"
      break
    fi
  done
  unset _candidate
fi
export PATH="${JAVA_HOME}/bin:${PATH}"
export _JAVA_OPTIONS="${_JAVA_OPTIONS:--XX:+UseSerialGC -Xss512k -Xmx1g}"
export DATASETS_MAX_WORKERS="${DATASETS_MAX_WORKERS:-1}"
# Triton must use the ptxas it ships with, not the system CUDA toolkit's.
# torch 2.8.0+cu128 / triton 3.4.0 bundle a matching ptxas 12.8; triton's
# ptx_get_version() only knows CUDA majors 10/11/12, so a host toolkit at 13.x
# raises at the first inductor-compiled kernel. Unsetting these restores the
# bundled toolchain. Drop once torch/triton are built against CUDA 13.
unset TRITON_PTXAS_PATH TRITON_CUOBJDUMP_PATH TRITON_NVDISASM_PATH
unset TRITON_CUDACRT_PATH TRITON_CUDART_PATH TRITON_CUPTI_INCLUDE_PATH TRITON_CUPTI_LIB_PATH
# WebShop starts multiple in-process JVMs; retain enough process slots when allowed.
ulimit -u 65536 2>/dev/null || true
export PYTHONPATH="${GTL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

_secret_file="${GTL_ROOT}/.secrets/wandb.env"
if [[ -r "${_secret_file}" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "${_secret_file}"
    set +a
fi
unset _secret_file

mkdir -p \
    "${GTL_DATA_ROOT}/alfworld" \
    "${GTL_DATA_ROOT}/webshop" \
    "${GTL_DATA_ROOT}/verl-agent" \
    "${GTL_MODEL_ROOT}" \
    "${GTL_CHECKPOINT_ROOT}" \
    "${GTL_EVALUATION_ROOT}" \
    "${GTL_TRAJECTORY_ROOT}" \
    "${GTL_LOG_ROOT}" \
    "${WANDB_DIR}" \
    "${HF_HOME}" \
    "${PIP_CACHE_DIR}" \
    "${TORCH_EXTENSIONS_DIR}"

# Every launcher execs an interpreter out of one of the prefixes above; if that
# prefix was never built, `exec` fails with a bare "No such file or directory".
# Defined as a function rather than a check at source time because this file is
# also sourced interactively and must never exit the user's shell.
gtl_require_env() {
    local prefix="$1" build_arg="$2"
    test -x "${prefix}/bin/python" || {
        printf 'No Python environment at %s; build it with `scripts/gtl/build_env.sh %s`.\n' \
            "${prefix}" "${build_arg}" >&2
        exit 1
    }
}
