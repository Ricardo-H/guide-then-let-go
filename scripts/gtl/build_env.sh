#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-${ROOT}/micromamba}"
MICROMAMBA="${MICROMAMBA:-${MAMBA_ROOT_PREFIX}/bin/micromamba}"
ENV_NAME=${1:-}
FORCE=${FORCE:-0}

case "${ENV_NAME}" in
  gtl|alfworld|webshop|sciworld)
    prefix="${ROOT}/conda-envs/alfworld"
    requirements="${ROOT}/scripts/gtl/requirements-qwen-cu128.txt"
    python_version=3.12.12
    install_profile=gtl
    ;;
  *)
    printf 'usage: %s {gtl|alfworld|webshop|sciworld}\n' "$0" >&2
    exit 2
    ;;
esac

if [[ -L "${prefix}" ]]; then
  printf 'Refusing to build over symlink: %s -> %s\n' "${prefix}" "$(readlink "${prefix}")" >&2
  exit 1
fi
if [[ "${FORCE}" == 1 && -e "${prefix}" ]]; then
  printf 'FORCE does not delete environments; archive %s explicitly first.\n' "${prefix}" >&2
  exit 1
fi
if [[ ! -x "${prefix}/bin/python" ]]; then
  MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX}" "${MICROMAMBA}" create -y -p "${prefix}" "python=${python_version}" pip
fi

if [[ "${install_profile}" == gtl ]]; then
  wheels="${ROOT}/cache/wheels/torch-cu128"
  PIP_CACHE_DIR="${ROOT}/cache/pip" "${prefix}/bin/python" -m pip install \
    --no-index --find-links "${wheels}" 'torch==2.8.0+cu128'
fi
PIP_CACHE_DIR="${ROOT}/cache/pip" "${prefix}/bin/python" -m pip install -r "${requirements}"
"${prefix}/bin/python" -m pip install --no-deps -e "${ROOT}"

freeze="${ROOT}/logs/environment/${ENV_NAME}-freeze.txt"
mkdir -p "$(dirname "${freeze}")"
"${prefix}/bin/python" -m pip freeze > "${freeze}"

case "${install_profile}" in
  gtl)
    "${prefix}/bin/python" -c 'import ray, torch, transformers, vllm; print(torch.__version__, transformers.__version__, vllm.__version__, ray.__version__)'
    ;;
esac

# A conda env built here must not carry .pth entries or shebangs pointing at some
# other checkout: pip -e installs and copied envs both do that silently, and the
# result imports a different tree than the one you are launching from.
if cat "${prefix}/lib/python"*/site-packages/*.pth 2>/dev/null \
    | grep -vE "^(${GTL_ROOT}(/|$)|#|import |[[:space:]]*$)" | grep -q .; then
  printf 'Environment contains a non-portable source reference (.pth outside %s): %s\n' \
    "${GTL_ROOT}" "${prefix}" >&2
  exit 1
fi
printf 'Environment ready: %s\n' "${prefix}"
