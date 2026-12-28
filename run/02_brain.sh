#!/usr/bin/env bash
# Stage 1: train the Brain (50 epochs; global batch 256 = 64 x N_GPUS_BRAIN). Resumable.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
load_config
# The Brain is initialized from the final Prismatic checkpoint (the repo also
# holds two earlier ones); only that file is downloaded.
PRISM_DIR="${MODELS_ROOT}/pretrained/prism-qwen25-extra-dinosiglip-224px-0_5b"
PRISM_FILE="checkpoints/step-020792-epoch-01-loss=0.5268.pt"
PRISM_CKPT="${PRISM_DIR}/${PRISM_FILE}"
if [[ ! -f "${PRISM_CKPT}" ]]; then
    conda run -n "${CONDA_ENV_TRAIN}" huggingface-cli download \
        Stanford-ILIAD/prism-qwen25-extra-dinosiglip-224px-0_5b "${PRISM_FILE}" --local-dir "${PRISM_DIR}"
fi
need_file "${PRISM_CKPT}"
OUT="${MODELS_ROOT}/brain"
RESUME=()
[[ -f "${OUT}/latest.pt" ]] && RESUME=(--resume_checkpoint "${OUT}/latest.pt")
conda run --no-capture-output -n "${CONDA_ENV_TRAIN}" torchrun --nproc_per_node="${N_GPUS_BRAIN}" \
    "${REPO_ROOT}/scripts/train_brain.py" \
    --data_path "${DATA_ROOT}/eval6_future8.jsonl" --feature_dir "${DATA_ROOT}/vggt_future8" \
    --prismatic_ckpt "${PRISM_CKPT}" --save_model_path "${OUT}" \
    --epochs 50 --batch_size 64 --learning_rate 1e-4 --log_file "${OUT}/train.log" "${RESUME[@]}"
need_file "${OUT}/epoch_050.pt"
log "Brain: ${OUT}/epoch_050.pt"
