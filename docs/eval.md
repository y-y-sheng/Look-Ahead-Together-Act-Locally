# Evaluation notes

## Rendering (Vulkan)

RoboFactory renders camera observations with SAPIEN, which needs the NVIDIA
Vulkan driver (`libGLX_nvidia.so.0` and an ICD file such as
`/usr/share/vulkan/icd.d/nvidia_icd.json`). `scripts/eval.py` picks up the ICD
automatically. Check with `vulkaninfo --summary`.

Headless compute nodes often ship the CUDA driver without the graphics
userspace. Then run evaluation inside an Apptainer/Singularity image that
contains only the NVIDIA graphics libraries **of exactly the host driver
version** (`cat /proc/driver/nvidia/version`), with the conda environment
bind-mounted from the host, and set `EVAL_APPTAINER_SIF` in `run/config.env`:

```bash
apptainer exec --nv --bind /path/to/repo --bind /path/to/conda image.sif \
    python scripts/eval.py --task LiftBarrier ...
```

## Hangs

On some machines SAPIEN occasionally hangs while creating the environment (no
error, no output). `run/06_eval.sh` wraps each task in `tools/eval_watchdog.py`,
which kills a worker whose log has been silent for `EVAL_IDLE_TIMEOUT_SECONDS`;
re-run the task, preferably on another GPU or machine. Running several
simulators on one GPU makes hangs more likely; `run/06_eval.sh` uses one per GPU.

## Determinism

Episode *i* uses seed `--seed + i` for the simulator, NumPy and PyTorch. Before
the first episode the script performs one throw-away reset and a few hold
steps, because the first frame rendered after creating an environment can
differ slightly from later ones (`--no_warmup` disables this). With the same
GPU type and software stack, re-running an evaluation reproduces the same
actions; across different machines, physics can differ at the 1e-6 level and
individual episodes can flip. `--action_trace` prints a hash of every action
chunk for such comparisons.
