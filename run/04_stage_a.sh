#!/usr/bin/env bash
# Stage A: one shared Brain-free Action Expert on PickMeat/StackCube/StrikeCube (200 epochs, 1 GPU).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
load_config
OUT="${MODELS_ROOT}/stage_a"
RESUME=()
if [[ -f "${OUT}/ae_shared.pt" ]]; then
    (( $(checkpoint_epochs "${OUT}/ae_shared.pt") >= 200 )) && { log "Stage A done"; exit 0; }
    RESUME=(--resume_checkpoint "${OUT}/ae_shared.pt")
fi
py "${CONDA_ENV_TRAIN}" "${REPO_ROOT}/scripts/train_stage_a.py" \
    --data_path "${DATA_ROOT}/singlerobot.jsonl" --raw_root "${DATASET_V1_ROOT}" \
    --lang_cache_dir "${DATA_ROOT}/lang_cache" \
    --normalizer_cache "${DATA_ROOT}/normalizers/singlerobot.pt" \
    --save_model_path "${OUT}" "${RESUME[@]}"
