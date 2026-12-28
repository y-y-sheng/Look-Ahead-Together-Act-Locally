#!/usr/bin/env bash
# Download the released Brain, the 16 Action Experts and the Stage-A expert.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
load_config
DEST="${MODELS_ROOT}/released"
conda run -n "${CONDA_ENV_TRAIN}" huggingface-cli download "${HF_MODEL_REPO}" --local-dir "${DEST}"
log "released checkpoints in ${DEST}. Evaluate them with:"
echo "  bash run/06_eval.sh --released"
