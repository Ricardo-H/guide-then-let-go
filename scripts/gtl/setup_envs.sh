#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../gtl_env.sh
source "${ROOT}/scripts/gtl_env.sh"

ENV_NAME=${1:-all}
INSTALL=${INSTALL:-0}
case "${ENV_NAME}" in
  alfworld)
    if [[ "${INSTALL}" == 1 ]]; then
      TORCH_WHEELS="${GTL_ROOT}/cache/wheels/torch-cu128"
      if compgen -G "${TORCH_WHEELS}/torch-2.8.0+cu128-*.whl" >/dev/null; then
        "${GTL_ENV}/bin/pip" install --no-index --find-links "${TORCH_WHEELS}" 'torch==2.8.0+cu128'
      fi
      "${GTL_ENV}/bin/pip" install -e "${GTL_ROOT}[vllm]" alfworld==0.4.2 gymnasium==0.29.1 stable-baselines3==2.6.0
    fi
    test -x "${GTL_ENV}/bin/python" || {
      printf 'No ALFWorld/trainer environment at %s; build it with `build_env.sh gtl`.\n' "${GTL_ENV}" >&2
      exit 1
    }
    test -f "${GTL_ROOT}/agent_system/environments/env_package/alfworld/configs/config_tw.yaml"
    # config_tw.yaml points at $ALFWORLD_DATA for both the game files and the
    # PDDL logic, and importing the package proves none of it is present. Check
    # what `alfworld-download -f` writes, or setup reports ok and the run dies
    # later inside a Ray worker.
    #
    # Only a warning under INSTALL=1: `alfworld-download` is a console script
    # from the alfworld wheel this very step installs, so the data cannot exist
    # yet the first time through. The plain (verify) invocation, which is what
    # `setup_envs.sh all` runs, still fails hard.
    alfworld_missing=
    for asset in json_2.1.1/train json_2.1.1/valid_seen json_2.1.1/valid_unseen; do
      test -d "${ALFWORLD_DATA}/${asset}" || alfworld_missing="${ALFWORLD_DATA}/${asset}"
    done
    for asset in logic/alfred.pddl logic/alfred.twl2; do
      test -s "${ALFWORLD_DATA}/${asset}" || alfworld_missing="${ALFWORLD_DATA}/${asset}"
    done
    if [[ -n "${alfworld_missing}" ]]; then
      printf 'Missing ALFWorld data: %s\n' "${alfworld_missing}" >&2
      printf 'Fetch it with `%s/bin/alfworld-download -f`.\n' "${GTL_ENV}" >&2
      [[ "${INSTALL}" == 1 ]] || exit 1
      printf 'note: continuing because INSTALL=1 -- alfworld-download ships with the wheel just installed.\n' >&2
    fi
    "${GTL_ENV}/bin/python" -c 'from agent_system.environments.env_package.alfworld import build_alfworld_envs, alfworld_projection; print("ALFWorld package OK")'
    ;;
  webshop)
    if [[ "${INSTALL}" == 1 ]]; then
      # Order and --no-deps both matter here. The vendored WebShop pins (numpy
      # 1.26, spacy 3.7) have to win over the trainer stack's, so they go last;
      # and `-e .[vllm]` *with* dependency resolution drags numpy 2.x back in,
      # which breaks spaCy's compiled extensions with "numpy.dtype size
      # changed". build_env.sh installs the project the same way, for the same
      # reason -- it has already resolved the full stack into this prefix.
      "${GTL_WEBSHOP_ENV}/bin/pip" install --no-deps -e "${GTL_ROOT}"
      "${GTL_WEBSHOP_ENV}/bin/pip" install -r "${GTL_ROOT}/agent_system/environments/env_package/webshop/webshop/requirements.txt"
    fi
    test -x "${GTL_WEBSHOP_ENV}/bin/python" || {
      printf 'No WebShop environment at %s; build it with `build_env.sh webshop`.\n' "${GTL_WEBSHOP_ENV}" >&2
      exit 1
    }
    test -f "${GTL_ROOT}/agent_system/environments/env_package/webshop/webshop/setup.sh"
    # All three JSONs are required: the engine opens items_human_ins.json
    # unconditionally, even under the profile default human_goals=false.
    for asset in items_shuffle_1000.json items_ins_v2_1000.json items_human_ins.json; do
      test -s "${WEBSHOP_DATA}/${asset}" || {
        printf 'Missing WebShop asset: %s/%s\n' "${WEBSHOP_DATA}" "${asset}" >&2
        printf 'Fetch the catalog: %s/bin/python %s/scripts/gtl/download_webshop_data.py\n' \
          "${GTL_ENV}" "${GTL_ROOT}" >&2
        exit 1
      }
    done
    test -s "${WEBSHOP_SEARCH_ENGINE}/indexes_1k/segments_1" || {
      printf 'Missing WebShop Lucene index: %s/indexes_1k\n' "${WEBSHOP_SEARCH_ENGINE}" >&2
      printf 'Build it from the catalog: %s/bin/python %s/scripts/gtl/build_webshop_index.py\n' \
        "${GTL_WEBSHOP_ENV}" "${GTL_ROOT}" >&2
      exit 1
    }
    # Importing the package alone does not touch the vendored engine, which is
    # where missing runtime deps actually bite (pyserini needs faiss; the
    # engine loads spaCy's en_core_web_sm). The sys.path append mirrors what
    # WebshopWorker.__init__ does at rollout time.
    "${GTL_WEBSHOP_ENV}/bin/python" -c '
import os, sys
sys.path.append(os.path.join(os.environ["GTL_ROOT"], "agent_system", "environments", "env_package", "webshop", "webshop"))
from web_agent_site.envs import WebAgentTextEnv
from agent_system.environments.env_package.webshop import build_webshop_envs, webshop_projection
print("WebShop package OK")'
    ;;
  sciworld)
    if [[ "${INSTALL}" == 1 ]]; then
      "${SCIWORLD_ENV}/bin/pip" install scienceworld==1.2.3
    fi
    test -x "${SCIWORLD_ENV}/bin/python" || {
      printf 'No ScienceWorld environment at %s; build it with `build_env.sh sciworld`.\n' "${SCIWORLD_ENV}" >&2
      exit 1
    }
    # ScienceWorld's simulator is a JVM process per env worker. java is not on the
    # bare PATH here; gtl_env.sh points JAVA_HOME at the bundled OpenJDK 21.
    test -x "${JAVA_HOME}/bin/java" || {
      printf 'ScienceWorld requires a JVM at %s/bin/java\n' "${JAVA_HOME}" >&2
      exit 1
    }
    # The variation splits are generated from the pinned jar rather than committed
    # by hand, so a missing file means the generator has not run in this deployment.
    # All three levels are checked: L2 (--splits unseen_task) has its own train set,
    # so a deployment missing only L2_idx.json would pass setup and then fail at
    # env construction time.  The index filenames keep RLVMR's L-numbering even
    # though the split labels are seen / unseen / unseen_task -- these files are
    # vendored artefacts checked byte-for-byte against variations_idx/rlvmr_reference/.
    for level in L0 L1 L2; do
      idx="${GTL_ROOT}/agent_system/environments/env_package/sciworld/variations_idx/${level}_idx.json"
      test -s "${idx}" || {
        printf 'Missing ScienceWorld variation index: %s\n' "${idx}" >&2
        printf 'Regenerate: %s/bin/python %s/agent_system/environments/env_package/sciworld/gen_variations_idx.py\n' \
          "${SCIWORLD_ENV}" "${GTL_ROOT}" >&2
        exit 1
      }
    done
    # Boot a throwaway JVM: proves the wheel's bundled jar loads under this JDK,
    # which is the one thing a present variation index does not by itself establish.
    "${SCIWORLD_ENV}/bin/python" -c 'from scienceworld import ScienceWorldEnv; e = ScienceWorldEnv(None, None, envStepLimit=1); e.close(); print("scienceworld wheel + bundled jar OK")'
    "${SCIWORLD_ENV}/bin/python" -c 'from agent_system.environments.env_package.sciworld import build_sciworld_envs, sciworld_projection; print("ScienceWorld package OK")'
    # Eval defaults to RLVMR ordering, which reads a reference index this
    # repository does not redistribute. Training does not, so this is a warning
    # rather than a failure -- `eval_sciworld.sh` preflights it properly.
    for level in L0 L1 L2; do
      ref="${GTL_ROOT}/agent_system/environments/env_package/sciworld/variations_idx/rlvmr_reference/${level}_idx.json"
      test -s "${ref}" || {
        printf 'note: RLVMR reference index absent (%s).\n' "${ref}" >&2
        printf '      Training is unaffected; evaluation needs `%s/bin/python %s/scripts/gtl/download_rlvmr_index.py`.\n' \
          "${SCIWORLD_ENV}" "${GTL_ROOT}" >&2
        break
      }
    done
    ;;
  all)
    # Check every dataset even after one fails. Aborting at the first failure
    # hides the state of the rest, and the first failure is usually WebShop's
    # assets -- a manual download that not everyone needs -- which is no reason
    # to leave ALFWorld and ScienceWorld unverified.
    rc=0
    failed=()
    for dataset in alfworld webshop sciworld; do
      printf '\n--- %s ---\n' "${dataset}"
      "$0" "${dataset}" || { failed+=("${dataset}"); rc=1; }
    done
    printf '\n=== summary ===\n'
    for dataset in alfworld webshop sciworld; do
      case " ${failed[*]:-} " in
        *" ${dataset} "*) printf '%-10s FAILED\n' "${dataset}" ;;
        *)                printf '%-10s ok\n'     "${dataset}" ;;
      esac
    done
    exit "${rc}"
    ;;
  *)
    printf 'usage: %s [alfworld|webshop|sciworld|all]\n' "$0" >&2
    exit 2
    ;;
esac
