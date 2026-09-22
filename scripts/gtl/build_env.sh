#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# ---------------------------------------------------------------------------
# Conda / micromamba resolver: prefer micromamba (faster), fall back to conda.
# Override either variable to point at a non-standard binary.
#
# The resolver assigns these globals rather than echoing its choice: capturing
# it with `$(...)` would run the function in a subshell, so both the binary it
# discovered and its `exit 1` would be discarded by the parent.
# ---------------------------------------------------------------------------
MICROMAMBA="${MICROMAMBA:-}"
CONDA_CMD="${CONDA_CMD:-}"
_CONDA_BACKEND=

_find_conda_cmd() {
  # 1. Caller-supplied micromamba
  if [[ -n "${MICROMAMBA}" && -x "${MICROMAMBA}" ]]; then
    _CONDA_BACKEND=micromamba; return
  fi
  # 2. Bundled micromamba under the checkout
  local bundled="${ROOT}/micromamba/bin/micromamba"
  if [[ -x "${bundled}" ]]; then
    MICROMAMBA="${bundled}"; _CONDA_BACKEND=micromamba; return
  fi
  # 3. micromamba on PATH
  if command -v micromamba >/dev/null 2>&1; then
    MICROMAMBA=micromamba; _CONDA_BACKEND=micromamba; return
  fi
  # 4. Caller-supplied conda / mamba
  if [[ -n "${CONDA_CMD}" ]] && command -v "${CONDA_CMD}" >/dev/null 2>&1; then
    _CONDA_BACKEND=conda; return
  fi
  # 5. conda / mamba on PATH (prefer mamba)
  if command -v mamba >/dev/null 2>&1; then
    CONDA_CMD=mamba; _CONDA_BACKEND=conda; return
  fi
  if command -v conda >/dev/null 2>&1; then
    CONDA_CMD=conda; _CONDA_BACKEND=conda; return
  fi
  printf 'No conda/mamba/micromamba found.  Install one, or set MICROMAMBA= or CONDA_CMD=.\n' >&2
  printf 'A standalone micromamba is enough:\n' >&2
  printf '  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C /usr/local bin/micromamba\n' >&2
  exit 1
}

_find_conda_cmd

_create_env() {
  local prefix="$1" python_ver="$2"
  if [[ "${_CONDA_BACKEND}" == micromamba ]]; then
    MAMBA_ROOT_PREFIX="${ROOT}/micromamba" \
      "${MICROMAMBA}" create -y -p "${prefix}" "python=${python_ver}" pip
  else
    "${CONDA_CMD}" create -y -p "${prefix}" "python=${python_ver}" pip
  fi
}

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
  _create_env "${prefix}" "${python_version}"
fi

# ---------------------------------------------------------------------------
# torch cu128: use the local wheel cache when present, fall back to the
# PyTorch index.  --no-index fails when the cache is absent, so we probe first.
# ---------------------------------------------------------------------------
wheels="${ROOT}/cache/wheels/torch-cu128"
if compgen -G "${wheels}/torch-2.8.0+cu128-*.whl" >/dev/null 2>&1; then
  PIP_CACHE_DIR="${ROOT}/cache/pip" "${prefix}/bin/python" -m pip install \
    --no-index --find-links "${wheels}" 'torch==2.8.0+cu128'
else
  printf 'Local wheel cache not found; installing torch from the PyTorch cu128 index.\n'
  PIP_CACHE_DIR="${ROOT}/cache/pip" "${prefix}/bin/python" -m pip install \
    --index-url 'https://download.pytorch.org/whl/cu128' 'torch==2.8.0+cu128'
fi
PIP_CACHE_DIR="${ROOT}/cache/pip" "${prefix}/bin/python" -m pip install -r "${requirements}"
if [[ "${install_profile}" == webshop ]]; then
  # The vendored WebShop pins (pyserini, gym 0.24, numpy 1.26, spacy 3.7, Flask).
  # These are why WebShop gets its own prefix rather than sharing the trainer one.
  PIP_CACHE_DIR="${ROOT}/cache/pip" "${prefix}/bin/python" -m pip install \
    -r "${ROOT}/agent_system/environments/env_package/webshop/webshop/requirements.txt"
  # pyserini imports faiss at module level, and the vendored engine loads
  # spaCy's en_core_web_sm on init. Neither is in the upstream requirements.txt
  # (upstream's setup.sh conda-installs faiss and spacy-downloads the model),
  # so both live here to keep the vendored file byte-identical.
  PIP_CACHE_DIR="${ROOT}/cache/pip" "${prefix}/bin/python" -m pip install 'faiss-cpu==1.15.0'
  PIP_CACHE_DIR="${ROOT}/cache/pip" "${prefix}/bin/python" -m pip install \
    'en_core_web_sm@https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl'
fi
# flash-attn is not in the requirements file: it has no universal wheel, so its
# setup.py resolves one at build time and needs torch already present. Installed
# last, and skipped if it is already importable.
#
# TMPDIR is pinned next to the pip cache because that setup.py fetches the
# prebuilt wheel into the build directory and then *renames* it into pip's wheel
# cache. A rename is not a copy, so it fails with EXDEV ("Invalid cross-device
# link") whenever /tmp and the checkout are on different filesystems -- the usual
# case when the checkout lives on a data disk.
if ! "${prefix}/bin/python" -c 'import flash_attn' >/dev/null 2>&1; then
  mkdir -p "${ROOT}/cache/tmp"
  PIP_CACHE_DIR="${ROOT}/cache/pip" TMPDIR="${ROOT}/cache/tmp" \
    "${prefix}/bin/python" -m pip install \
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
    | grep -vE "^(${ROOT}(/|$)|#|import |[[:space:]]*$)" | grep -q .; then
  printf 'Environment contains a non-portable source reference (.pth outside %s): %s\n' \
    "${ROOT}" "${prefix}" >&2
  exit 1
fi
printf 'Environment ready: %s\n' "${prefix}"
