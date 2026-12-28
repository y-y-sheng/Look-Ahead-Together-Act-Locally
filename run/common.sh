# Shared helpers for run/*.sh. Source, do not execute.
set -euo pipefail

RUN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${RUN_DIR}/.." && pwd)"
SIX_TASKS=(LiftBarrier PlaceFood TakePhoto ThreeRobotsStackCube TwoRobotsStackCube CameraAlignment)
SOURCE_TASKS=(PickMeat StackCube StrikeCube)
declare -A ARMS=([LiftBarrier]=2 [PlaceFood]=2 [TakePhoto]=4
                 [ThreeRobotsStackCube]=3 [TwoRobotsStackCube]=2 [CameraAlignment]=3)

log()  { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
warn() { printf '[%s] WARNING: %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die()  { printf '[%s] ERROR: %s\n' "$(date +%H:%M:%S)" "$*" >&2; exit 1; }
need_file() { [[ -f "$1" ]] || die "missing $1${2:+ -- $2}"; }
need_dir()  { [[ -d "$1" && -n "$(ls -A "$1" 2>/dev/null)" ]] || die "missing or empty $1${2:+ -- $2}"; }

load_config() {
    local cfg="${RUN_DIR}/config.env"
    [[ -f "${cfg}" ]] || die "copy run/config.env.example to run/config.env and edit it"
    # shellcheck disable=SC1090
    source "${cfg}"
    export DATA_ROOT MODELS_ROOT DATASET_V1_ROOT DATASET_V2_ROOT
    export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
}

# py <env> args...  -- python inside a conda env, unbuffered.
py() { local env="$1"; shift; conda run --no-capture-output -n "${env}" python -u "$@"; }

# Read commands (one per line) from stdin and run them N at a time, one GPU
# each. A literal {gpu} in a command is replaced by the assigned GPU index.
gpu_pool() {
    local n="$1" line i failed=0
    local -a visible=() pid=()
    if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then IFS=, read -r -a visible <<< "${CUDA_VISIBLE_DEVICES}"; fi
    while IFS= read -r line; do
        [[ -z "${line}" ]] && continue
        while true; do
            for ((i = 0; i < n; i++)); do
                if [[ -z "${pid[i]:-}" ]] || ! kill -0 "${pid[i]}" 2>/dev/null; then
                    if [[ -n "${pid[i]:-}" ]]; then wait "${pid[i]}" || failed=1; fi
                    log "GPU ${i}: ${line}"
                    CUDA_VISIBLE_DEVICES="${visible[i]:-${i}}" bash -c "${line//\{gpu\}/${i}}" &
                    pid[i]=$!
                    continue 3
                fi
            done
            sleep 5
        done
    done
    for ((i = 0; i < n; i++)); do
        if [[ -n "${pid[i]:-}" ]]; then wait "${pid[i]}" || failed=1; fi
    done
    return "${failed}"
}

checkpoint_epochs() {  # total epochs recorded in an expert checkpoint, 0 if absent
    [[ -f "$1" ]] || { echo 0; return; }
    py "${CONDA_ENV_TRAIN}" -c 'import sys,torch; p=torch.load(sys.argv[1],map_location="cpu",weights_only=False); print(int(p.get("total_epochs",p.get("epoch",0))))' "$1"
}
