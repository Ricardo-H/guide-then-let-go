#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-${ROOT}/micromamba}"
MICROMAMBA="${MICROMAMBA:-${MAMBA_ROOT_PREFIX}/bin/micromamba}"
ENV_NAME=${1:-}
FORCE=${FORCE:-0}

case "${ENV_NAME}" in
  gtl|alfworld|sciworld)
    prefix="${ROOT}/conda-envs/alfworld"
    requirements="${ROOT}/scripts/gtl/requirements-qwen-cu128.txt"
    python_version=3.12.12
    install_profile=gtl
    ;;
  webshop)
    # WebShop cannot share the trainer environment: it pins numpy 1.26, gym 0.24
    # and spacy 3.7, which the trainer stack (numpy 2.x) does not satisfy. Same
    # torch / vLLM / Ray / Transformers versions, plus the vendored WebShop pins.
    prefix="${ROOT}/conda-envs/webshop"
    requirements="${ROOT}/scripts/gtl/requirements-qwen-cu128.txt"
    python_version=3.12.12
    install_profile=webshop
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

# Both profiles run the same trainer stack, so both need the cu128 torch wheel
# ahead of the requirements file (which pins a bare torch==2.8.0).
wheels="${ROOT}/cache/wheels/torch-cu128"
PIP_CACHE_DIR="${ROOT}/cache/pip" "${prefix}/bin/python" -m pip install \
  --no-index --find-links "${wheels}" 'torch==2.8.0+cu128'
PIP_CACHE_DIR="${ROOT}/cache/pip" "${prefix}/bin/python" -m pip install -r "${requirements}"
if [[ "${install_profile}" == webshop ]]; then
  # The vendored WebShop pins (pyserini, gym 0.24, numpy 1.26, spacy 3.7, Flask).
  # These are why WebShop gets its own prefix rather than sharing the trainer one.
  PIP_CACHE_DIR="${ROOT}/cache/pip" "${prefix}/bin/python" -m pip install \
    -r "${ROOT}/agent_system/environments/env_package/webshop/webshop/requirements.txt"
fi
# flash-attn is not in the requirements file: it has no universal wheel, so pip
# falls back to a source build that needs torch already present. Installed last,
# and skipped if it is already importable.
if ! "${prefix}/bin/python" -c 'import flash_attn' >/dev/null 2>&1; then
  PIP_CACHE_DIR="${ROOT}/cache/pip" "${prefix}/bin/python" -m pip install \
    --no-build-isolation 'flash-attn==2.8.3.post1'
fi
"${prefix}/bin/python" -m pip install --no-deps -e "${ROOT}"

freeze="${ROOT}/logs/environment/${ENV_NAME}-freeze.txt"
mkdir -p "$(dirname "${freeze}")"
"${prefix}/bin/python" -m pip freeze > "${freeze}"

"${prefix}/bin/python" -c 'import ray, torch, transformers, vllm; print(torch.__version__, transformers.__version__, vllm.__version__, ray.__version__)'
if [[ "${install_profile}" == webshop ]]; then
  "${prefix}/bin/python" -c 'import pyserini, gym, spacy; print("webshop deps OK")'
fi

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
