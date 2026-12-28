#!/usr/bin/env bash
# Stage B (50 epochs, adapters only) then Stage C (+150 epochs, whole expert)
# for all 16 (task, arm) experts, one GPU each. Resumable per expert.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
load_config
SOURCE_AE="${MODELS_ROOT}/stage_a/ae_shared.pt"
need_file "${SOURCE_AE}" "run 04_stage_a.sh"
need_file "${DATA_ROOT}/brain_latents/_meta.json" "run 03_cache.sh"
B_DIR="${MODELS_ROOT}/stage_b"
C_DIR="${MODELS_ROOT}/experts"
common="--data_path ${DATA_ROOT}/eval6_future8.jsonl --raw_root ${DATASET_V2_ROOT} --decoded_root ${DATA_ROOT}/decoded/raw --latent_root ${DATA_ROOT}/brain_latents --lang_cache_dir ${DATA_ROOT}/lang_cache --normalizer_cache ${DATA_ROOT}/normalizers/{task}_arm{arm}.pt"
cmd="conda run --no-capture-output -n ${CONDA_ENV_TRAIN} python -u ${REPO_ROOT}/scripts/train_expert.py"

stage() {  # <dir> <unfreeze> <target total epochs> <start checkpoint dir or "">
    local dir="$1" unfreeze="$2" target="$3" from="$4" task arm have start
    for task in "${SIX_TASKS[@]}"; do
        for ((arm = 0; arm < ARMS[${task}]; arm++)); do
            local out="${dir}/dp_${task}_arm${arm}.pt"
            if [[ -f "${out}" ]]; then start="--resume ${out}"; have="$(checkpoint_epochs "${out}")"
            elif [[ -n "${from}" ]]; then start="--resume ${from}/dp_${task}_arm${arm}.pt"; have="$(checkpoint_epochs "${from}/dp_${task}_arm${arm}.pt")"
            else start="--source_ae ${SOURCE_AE}"; have=0
            fi
            (( have >= target )) && continue
            echo "${cmd} --task ${task} --arm ${arm} ${start} --unfreeze ${unfreeze} --epochs $((target - have)) --save_model_path ${dir} ${common}"
        done
    done | gpu_pool "${N_GPUS}"
}
stage "${B_DIR}" none 50 "" || die "Stage B failed (re-run to resume)"
stage "${C_DIR}" all 200 "${B_DIR}" || die "Stage C failed (re-run to resume)"
log "experts: ${C_DIR}"
