#!/usr/bin/env bash
# Run the trained Brain once over the dataset and cache blocks 8/13/18/23.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
load_config
BRAIN="${BRAIN_CKPT:-${MODELS_ROOT}/brain/epoch_050.pt}"
need_file "${BRAIN}" "run 02_brain.sh or download_pretrained.sh"
OUT="${DATA_ROOT}/brain_latents"
for ((i = 0; i < N_GPUS; i++)); do
    echo "conda run --no-capture-output -n ${CONDA_ENV_TRAIN} python -u ${REPO_ROOT}/scripts/cache_latents.py --brain_ckpt ${BRAIN} --jsonl ${DATA_ROOT}/eval6_future8.jsonl --output_root ${OUT} --skip_existing --num_shards ${N_GPUS} --shard_index ${i} --device cuda:0"
done | gpu_pool "${N_GPUS}" || die "latent caching failed"
need_file "${OUT}/_meta.json"
log "latents: ${OUT}"
