#!/usr/bin/env bash
# Closed-loop evaluation: 6 tasks x N_EVAL_EPISODES, one simulator per GPU.
# Defaults to the trained models; --released evaluates the downloaded
# checkpoints; BRAIN_CKPT / DP_DIR evaluate any others.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
load_config
if [[ "${1:-}" == "--released" ]]; then
    BRAIN_CKPT="${MODELS_ROOT}/released/brain/brain.pt"
    DP_DIR="${MODELS_ROOT}/released/experts"
fi
BRAIN="${BRAIN_CKPT:-${MODELS_ROOT}/brain/epoch_050.pt}"
DP="${DP_DIR:-${MODELS_ROOT}/experts}"
need_file "${BRAIN}"
need_dir "${DP}"
OUT="${EVAL_OUT:-${MODELS_ROOT}/eval/$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${OUT}"
if [[ -n "${EVAL_APPTAINER_SIF}" ]]; then
    EVAL_PYTHON="$(conda run -n "${CONDA_ENV_EVAL}" which python)"
    # The container sees only $HOME plus what is bound here: the repo, the conda
    # env, the checkpoints, the outputs and the Hugging Face cache (real paths,
    # so symlinks into them resolve), plus EVAL_APPTAINER_BINDS.
    binds=()
    for path in "${REPO_ROOT}" "$(dirname "$(dirname "${EVAL_PYTHON}")")" "$(dirname "${BRAIN}")" "${DP}" "${OUT}" \
                "${HF_HOME:-${HOME}/.cache/huggingface}"; do
        [[ -e "${path}" ]] && binds+=("$(readlink -f "${path}")")
    done
    BIND="$(IFS=,; echo "${binds[*]}")${EVAL_APPTAINER_BINDS:+,${EVAL_APPTAINER_BINDS}}"
    PY="apptainer exec --nv --bind ${BIND} ${EVAL_APPTAINER_SIF} ${EVAL_PYTHON} -u"
else
    PY="conda run --no-capture-output -n ${CONDA_ENV_EVAL} python -u"
fi
for task in "${SIX_TASKS[@]}"; do
    echo "python3 ${REPO_ROOT}/tools/eval_watchdog.py --log ${OUT}/${task}.log --idle-timeout ${EVAL_IDLE_TIMEOUT_SECONDS} -- ${PY} ${REPO_ROOT}/scripts/eval.py --task ${task} --brain_ckpt ${BRAIN} --dp_dir ${DP} --num_episodes ${N_EVAL_EPISODES} --seed ${EVAL_SEED} --device cuda:0 --results_json ${OUT}/${task}.json"
done | gpu_pool "${N_GPUS}" || warn "some task did not finish -- see ${OUT}/*.log"
python3 "${REPO_ROOT}/tools/summarize_eval.py" "${OUT}"
