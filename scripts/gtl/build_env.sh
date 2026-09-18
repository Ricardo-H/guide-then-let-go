#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-${ROOT}/micromamba}"
MICROMAMBA="${MICROMAMBA:-${MAMBA_ROOT_PREFIX}/bin/micromamba}"
ENV_NAME=${1:-}
FORCE=${FORCE:-0}

case "${ENV_NAME}" in
  gtl|alfworld|webshop|search)
    prefix="${ROOT}/conda-envs/alfworld"
    requirements="${ROOT}/scripts/gtl/requirements-qwen-cu128.txt"
    python_version=3.12.12
    install_profile=gtl
    ;;
  gemma4)
    prefix="${ROOT}/conda-envs/search-qa/gemma4"
    requirements="${ROOT}/scripts/gtl/requirements-gemma4-cu129.txt"
    python_version=3.12
    install_profile=gemma4
    ;;
  search-retriever)
    prefix="${ROOT}/conda-envs/search-qa/retriever"
    requirements="${ROOT}/scripts/gtl/requirements-search-retriever-cu12.txt"
    python_version=3.10
    install_profile=search-retriever
    ;;
  *)
    printf 'usage: %s {alfworld|webshop|search|gtl|gemma4|search-retriever}\n' "$0" >&2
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
elif [[ "${install_profile}" == gemma4 ]]; then
  uv_bin="${UV_BIN:-$(command -v uv || true)}"
  test -x "${uv_bin}" || { printf 'uv is required to install the cu129 Gemma stack\n' >&2; exit 1; }
  "${uv_bin}" pip install --python "${prefix}/bin/python" \
    torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 \
    --index https://download.pytorch.org/whl/cu129
fi
PIP_CACHE_DIR="${ROOT}/cache/pip" "${prefix}/bin/python" -m pip install -r "${requirements}"
if [[ "${install_profile}" == search-retriever ]]; then
  faiss_wheel="${ROOT}/cache/wheels/faiss-h200/faiss_gpu_cu12-1.14.1.post1-cp310-cp310-manylinux_2_17_x86_64.whl"
  if [[ -f "${faiss_wheel}" ]]; then
    "${prefix}/bin/python" -m pip install --force-reinstall --no-deps "${faiss_wheel}"
    runtime_source="${ROOT}/conda-envs/_archive/search-retriever.external-link-20260908/lib"
    for library in libfaiss.so libmkl_intel_lp64.so.2 libmkl_gnu_thread.so.2 libmkl_core.so.2; do
      if [[ ! -f "${prefix}/lib/${library}" && -f "${runtime_source}/${library}" ]]; then
        cp "${runtime_source}/${library}" "${prefix}/lib/${library}"
      fi
    done
  fi
fi
if [[ "${install_profile}" != search-retriever ]]; then
  "${prefix}/bin/python" -m pip install --no-deps -e "${ROOT}"
fi

freeze="${ROOT}/logs/environment/${ENV_NAME}-freeze.txt"
mkdir -p "$(dirname "${freeze}")"
"${prefix}/bin/python" -m pip freeze > "${freeze}"

case "${install_profile}" in
  gtl)
    "${prefix}/bin/python" -c 'import ray, torch, transformers, vllm; print(torch.__version__, transformers.__version__, vllm.__version__, ray.__version__)'
    ;;
  gemma4)
    "${prefix}/bin/python" -c 'import ray, torch, transformers; print(torch.__version__, transformers.__version__, ray.__version__)'
    ;;
  search-retriever)
    "${prefix}/bin/python" -c 'import faiss, fastapi, torch, transformers, uvicorn; print(torch.__version__, transformers.__version__)'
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
