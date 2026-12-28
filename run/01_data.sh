#!/usr/bin/env bash
# Download and preprocess the data.
#   1. assemble the dataset root: PlaceFood + ThreeRobotsStackCube from our
#      recollection (HF_DATA_REPO), the other four tasks and the three
#      single-robot pretraining tasks from the public RoboFactory dataset;
#   2. convert demos to jsonl + 224x224 JPEG views;
#   3. VGGT features, and the future (t+8) alignment targets;
#   4. decoded-image cache for the Action Experts;
#   5. frozen instruction embeddings (downloaded);
#   6. camera-layout check of every task against the config eval will use.
# Idempotent: completed steps are skipped.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
load_config
mkdir -p "${DATA_ROOT}" "${DATASET_V1_ROOT}" "${DATASET_V2_ROOT}"
P() { py "${CONDA_ENV_TRAIN}" "$@"; }

# 1. raw data -----------------------------------------------------------------
if [[ ! -f "${DATASET_V2_ROOT}/PlaceFood/PlaceFood.h5" || ! -f "${DATASET_V2_ROOT}/ThreeRobotsStackCube/ThreeRobotsStackCube.h5" ]]; then
    conda run -n "${CONDA_ENV_TRAIN}" huggingface-cli download "${HF_DATA_REPO}" \
        --repo-type dataset --local-dir "${DATASET_V2_ROOT}"
fi
for task in LiftBarrier TakePhoto TwoRobotsStackCube CameraAlignment "${SOURCE_TASKS[@]}"; do
    if [[ ! -f "${DATASET_V1_ROOT}/${task}/${task}.h5" ]]; then
        conda run -n "${CONDA_ENV_TRAIN}" huggingface-cli download FACEONG/RoboFactory_Dataset \
            --repo-type dataset --local-dir "${DATASET_V1_ROOT}" --include "${task}/*"
    fi
done
for task in LiftBarrier TakePhoto TwoRobotsStackCube CameraAlignment; do
    [[ -e "${DATASET_V2_ROOT}/${task}" ]] || ln -s "$(cd "${DATASET_V1_ROOT}/${task}" && pwd)" "${DATASET_V2_ROOT}/${task}"
done
log "checking demo cameras against the eval configs"
P "${REPO_ROOT}/tools/check_dataset_contract.py" "${DATASET_V2_ROOT}" "${SIX_TASKS[@]}" \
    || die "camera layout of the demos does not match the eval configs"

# 2. conversion (one resumable shard per task, run in parallel on CPU, then merged)
convert() {  # <dataset_root> <image_dir> <shard_dir> <train_jsonl> <idx_jsonl> tasks...
    local root="$1" images="$2" shards="$3" out="$4" out_idx="$5"; shift 5
    local task pids=()
    if [[ -f "${out_idx}" ]]; then return; fi
    for task in "$@"; do
        [[ -f "${shards}/${task}.done" ]] && continue
        ( P "${REPO_ROOT}/preprocessing/convert_demos.py" --dataset_base "${root}" --tasks "${task}" \
              --shard_only --shard_dir "${shards}" --image_output_dir "${images}" \
          && touch "${shards}/${task}.done" ) &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "${pid}" || die "demo conversion failed"; done
    P "${REPO_ROOT}/preprocessing/convert_demos.py" --tasks "$@" --merge_shards \
        --shard_dir "${shards}" --train_jsonl "${out}" --idx_jsonl "${out_idx}"
}
JSONL="${DATA_ROOT}/eval6.jsonl"
IDX_JSONL="${DATA_ROOT}/eval6_idx.jsonl"
convert "${DATASET_V2_ROOT}" "${DATA_ROOT}/images" "${DATA_ROOT}/shards" "${JSONL}" "${IDX_JSONL}" "${SIX_TASKS[@]}"
SRC_JSONL="${DATA_ROOT}/singlerobot.jsonl"
convert "${DATASET_V1_ROOT}" "${DATA_ROOT}/images_singlerobot" "${DATA_ROOT}/shards_singlerobot" \
    "${SRC_JSONL}" "${DATA_ROOT}/singlerobot_idx.jsonl" "${SOURCE_TASKS[@]}"

# 3. VGGT features and future targets ------------------------------------------
FEATURES="${DATA_ROOT}/vggt"
for ((i = 0; i < N_GPUS; i++)); do
    echo "conda run --no-capture-output -n ${CONDA_ENV_TRAIN} python -u ${REPO_ROOT}/preprocessing/extract_vggt_features.py --jsonl ${IDX_JSONL} --output_dir ${FEATURES} --num_shards ${N_GPUS} --shard_id ${i}"
done | gpu_pool "${N_GPUS}" || die "VGGT feature extraction failed"
FUTURE_JSONL="${DATA_ROOT}/eval6_future8.jsonl"
FUTURE_FEATURES="${DATA_ROOT}/vggt_future8"
if [[ ! -f "${FUTURE_JSONL}" ]]; then
    P "${REPO_ROOT}/preprocessing/make_future_targets.py" --N 8 --source_jsonl "${JSONL}" \
        --source_feature_dir "${FEATURES}" --output_jsonl "${FUTURE_JSONL}" \
        --output_feature_dir "${FUTURE_FEATURES}" --feature_filename vggt.npz
fi

# 4. decoded images --------------------------------------------------------------
P "${REPO_ROOT}/preprocessing/decode_images.py" --raw_root "${DATASET_V2_ROOT}" --jsonl "${FUTURE_JSONL}" \
    --codec raw --out_root "${DATA_ROOT}/decoded" --verify 200

# 5. frozen instruction embeddings: the exact caches the released experts were
#    trained with are downloaded. Set BUILD_LANG_CACHE=1 to recompute them with
#    the SigLIP 2 text tower instead (needs network; tiny numeric differences
#    against the released caches are possible).
if [[ "${BUILD_LANG_CACHE:-0}" == 1 ]]; then
    for subset in "${SIX_TASKS[@]}" "${SOURCE_TASKS[*]}"; do
        # shellcheck disable=SC2086
        P "${REPO_ROOT}/preprocessing/build_language_cache.py" --tasks ${subset} --cache_dir "${DATA_ROOT}/lang_cache"
    done
else
    conda run -n "${CONDA_ENV_TRAIN}" huggingface-cli download "${HF_MODEL_REPO}" --include "lang_cache/*" \
        --local-dir "${DATA_ROOT}"
fi

log "data ready: ${FUTURE_JSONL}"
