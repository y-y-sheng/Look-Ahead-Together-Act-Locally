#!/usr/bin/env bash
# Create the two conda environments and download RoboFactory's 3D assets.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
load_config
command -v conda >/dev/null || die "conda not found"

make_env() {
    local name="$1" req="$2"
    if conda env list | awk '{print $1}' | grep -qx "${name}"; then
        log "conda env ${name} exists; updating packages"
    else
        conda create -y -n "${name}" python=3.10
    fi
    conda run -n "${name}" pip install torch==2.7.0 torchvision==0.22.0 \
        --index-url https://download.pytorch.org/whl/cu126
    conda run -n "${name}" pip install -r "${REPO_ROOT}/environment/${req}"
}

make_env "${CONDA_ENV_TRAIN}" requirements.txt
# VGGT (alignment targets) without its dependencies: its metadata pins numpy<2,
# which would conflict with requirements.txt; the model code needs only torch,
# einops, huggingface_hub and numpy, all installed above.
conda run -n "${CONDA_ENV_TRAIN}" pip install --no-deps \
    "vggt @ git+https://github.com/facebookresearch/vggt.git@a288dd0f14786c93483e45524328726ab7b1b4ce"
conda run -n "${CONDA_ENV_TRAIN}" python -c "from vggt.models.vggt import VGGT" || die "VGGT import failed"
make_env "${CONDA_ENV_EVAL}" requirements-sim.txt

ASSETS="${REPO_ROOT}/third_party/RoboFactory/robofactory/assets"
if [[ ! -f "${ASSETS}/.download_complete" ]]; then
    # 1353 small files. Plain HTTP downloads (no xet): xet requests one Hub API
    # token per file and exhausts the 1000-requests/5-min quota. Resumable.
    log "downloading RoboFactory assets"
    for attempt in 1 2 3 4 5 6; do
        if HF_HUB_DISABLE_XET=1 py "${CONDA_ENV_EVAL}" -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(repo_id='sparklexfantasy/RoboFactory_asset', repo_type='dataset', local_dir=sys.argv[1])" "${ASSETS}"; then
            touch "${ASSETS}/.download_complete"
            break
        fi
        (( attempt < 6 )) || die "RoboFactory asset download failed; re-run run/00_setup.sh later (it resumes)"
        warn "asset download interrupted (attempt ${attempt}/6, often Hugging Face rate limiting); retrying in 5 min"
        sleep 300
    done
fi
if command -v vulkaninfo >/dev/null && vulkaninfo --summary >/dev/null 2>&1; then
    log "Vulkan OK"
else
    warn "no working Vulkan driver found: simulation (eval) needs one -- see docs/eval.md"
fi
log "setup done"
