# [ICLR 2027] Look Ahead Together, Act Locally: Learning a Shared Predictive Brain for Multi-Robot Manipulation

[![Paper](https://img.shields.io/badge/Paper-ICLR%202027-8c1b13)](https://openreview.net/forum?id=zt2ptiGCWN)
[![Project Page](https://img.shields.io/badge/Project-Page-1f6feb)](https://look-ahead-together.github.io)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97-Models-yellow)](https://huggingface.co/YuYangSheng/Look-Ahead-Together-Act-Locally)
[![Data](https://img.shields.io/badge/%F0%9F%A4%97-Data-yellow)](https://huggingface.co/datasets/YuYangSheng/Look-Ahead-Together-Act-Locally)
[![Python](https://img.shields.io/badge/Python-3.10-green)](#-installation)

**Authors:** Yu-Yang Sheng<sup>1</sup>, Chang-Hsun Wu<sup>1</sup>, Kuei-Chun Wang<sup>1</sup>,
Hung-Kai Chung<sup>1</sup>, [Sheng-Yu Huang](https://research.nvidia.com/labs/twn/author/sheng-yu-huang/)<sup>2</sup>, [Chi-Pin Huang](https://jasper0314-huang.github.io/)<sup>2†</sup>,
[Yu-Chiang Frank Wang](https://vllab.ee.ntu.edu.tw/ycwang.html)<sup>1,2†</sup>

<sup>1</sup>National Taiwan University &nbsp; <sup>2</sup>NVIDIA &nbsp; <sup>†</sup>Equal advising

Official implementation. A **shared predictive Brain** sees all robots'
observations and learns a shared prediction of the collaborative future;
each robot keeps its own **Action Expert**, adapted from a pretrained
single-robot policy, that acts on local inputs under the Brain's guidance.

## 📰 News

* [2026/12] Code, checkpoints and data released.
* Accepted to **ICLR 2027**. 🎉

[**Overview**](#-overview) | [**Installation**](#-installation) | [**Evaluate**](#-evaluate-the-released-checkpoints) |
[**Train**](#-train-from-scratch) | [**Data**](#-data) | [**Citation**](#-citation)

<p align="center"><img src="assets/teaser.gif" width="100%"></p>

## 🧠 Overview

<p align="center"><img src="assets/overview.png" width="100%"></p>

**Learn to look ahead together (Stage 1).** The Brain, a Prismatic VLM
(Qwen2.5-0.5B with frozen DINOv2 + SigLIP vision towers), reads all robots'
current views and the instruction and produces per-view query tokens
(4 view slots x 4 tokens). Their hidden states at blocks 8/13/18/23 are
concatenated, decoded by a small projector, and aligned with the
[VGGT](https://github.com/facebookresearch/vggt) features of the views
**H = 8 steps in the future**. The 3D teacher, the future views and the
projector are used only for training.

**Learn to act locally (Stage 2).** Each robot's Action Expert is a
conditional-UNet diffusion policy, initialized from a single-robot policy
pretrained on three single-robot tasks. It sees only its own camera,
proprioception and a frozen instruction embedding, and receives the frozen
Brain's guidance for its view slot through 12 zero-initialized residual
cross-attention adapters, one after every U-Net block. Adapters are trained
first, then each Expert is fine-tuned together with its adapters. Experts are
adapted independently and sample their actions independently.

| step | what is trained | data | epochs | script |
|---|---|---|---|---|
| Stage 1 | Brain (projector + LM), future 3D alignment | 6 tasks | 50 | `run/02_brain.sh` |
| Stage 2, pretraining | one shared single-robot Action Expert | PickMeat, StackCube, StrikeCube | 200 | `run/04_stage_a.sh` |
| Stage 2, adapters | the guidance adapters of each (task, robot) Expert | 6 tasks | 50 | `run/05_experts.sh` |
| Stage 2, fine-tuning | each Expert + its adapters | 6 tasks | 150 | `run/05_experts.sh` |

### Results

Success rate (%) on six [RoboFactory](https://github.com/MARS-EAI/RoboFactory)
tasks (paper, Table 1: mean of three training runs, 300 episodes per task each):

| LiftBarrier | PlaceFood | TwoRobotsStackCube | CameraAlignment | ThreeRobotsStackCube | TakePhoto | mean |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 97.0 | 81.3 | 80.8 | 97.4 | 85.4 | 78.6 | **86.8 ± 3.0** |

The released checkpoints are a single training run; expect a few points of
run-to-run spread per task when re-evaluating. This repository covers the
RoboFactory experiments.

## 💻 Installation

Linux, NVIDIA GPU, CUDA 12.x, conda. Simulation additionally needs a
Vulkan-capable NVIDIA driver (see [docs/eval.md](docs/eval.md) for headless
servers).

```bash
git clone https://github.com/y-y-sheng/Look-Ahead-Together-Act-Locally.git
cd Look-Ahead-Together-Act-Locally
cp run/config.env.example run/config.env      # edit paths and GPU counts
bash run/00_setup.sh                          # two conda envs + RoboFactory assets
```

## 🤖 Evaluate the released checkpoints

```bash
bash run/download_pretrained.sh
bash run/06_eval.sh --released
```

`run/06_eval.sh` runs one simulator per GPU and prints the per-task and mean
success rates. A single task:

```bash
conda activate brainpolicy_sim
python scripts/eval.py --task LiftBarrier --brain_ckpt <brain.pt> --dp_dir <experts> \
    --num_episodes 100 --seed 3000
```

## 🔧 Train from scratch

```bash
bash run/01_data.sh      # download + preprocess (~1.5 TB under DATA_ROOT)
bash run/02_brain.sh     # Stage 1: Brain, 50 epochs, ~1 day on 4 H200
bash run/03_cache.sh     # cache the frozen Brain's guidance tokens
bash run/04_stage_a.sh   # Stage 2: single-robot pretraining, ~2 h on 1 GPU
bash run/05_experts.sh   # Stage 2: adapters, then Expert fine-tuning (16 Experts, one GPU each)
bash run/06_eval.sh
```

Every step is resumable: re-running a script continues from the last
checkpoint. To skip single-robot pretraining, put the released
`stage_a/ae_shared.pt` at `$MODELS_ROOT/stage_a/ae_shared.pt`.
Hyperparameters are the scripts' defaults; see [docs/details.md](docs/details.md).

## 📦 Data

* **PlaceFood and ThreeRobotsStackCube** use demonstrations re-collected with
  the released RoboFactory simulator
  ([data](https://huggingface.co/datasets/YuYangSheng/Look-Ahead-Together-Act-Locally)).
  The public PlaceFood demonstrations were generated by a pre-release
  simulator whose initial object placement differs from the one used for
  evaluation, and the stock ThreeRobotsStackCube scene renders all cameras from
  the same pose (we use `three_robots_stack_cube_v2.yaml`, one viewpoint per
  robot). `tools/collect_demos.py` regenerates them.
* **The other four tasks and the three single-robot pretraining tasks** come
  from the public [RoboFactory dataset](https://huggingface.co/datasets/FACEONG/RoboFactory_Dataset).

You do not need to collect anything: `run/01_data.sh` downloads both and
checks every task's recorded camera poses against the scene config used for
evaluation (`tools/check_dataset_contract.py`).

## 🗂 Repository layout

| path | contents |
|---|---|
| `brainpolicy/brain/` | Brain model, latent attention mask, batch assembly, alignment projector, closed-loop predictor |
| `brainpolicy/policy/` | Action Expert, guidance adapters, datasets, instruction embeddings |
| `scripts/` | `train_brain.py`, `cache_latents.py`, `train_stage_a.py`, `train_expert.py`, `eval.py` |
| `preprocessing/` | demo conversion, VGGT features, future targets, decoded-image cache, instruction cache |
| `run/` | end-to-end pipeline |
| `tools/` | dataset/config checks, demo collection, eval utilities |
| `third_party/RoboFactory/` | the RoboFactory simulator (MIT), including Diffusion Policy components |

## 🙏 Acknowledgments

This work builds on [RoboFactory](https://github.com/MARS-EAI/RoboFactory),
[Diffusion Policy](https://github.com/real-stanford/diffusion_policy),
[Prismatic VLMs](https://github.com/TRI-ML/prismatic-vlms) and the
[Qwen2.5-0.5B Prismatic checkpoint](https://huggingface.co/Stanford-ILIAD/prism-qwen25-extra-dinosiglip-224px-0_5b)
released with MiniVLA, [VGGT](https://github.com/facebookresearch/vggt),
[Qwen2.5](https://github.com/QwenLM/Qwen2.5),
[DINOv2](https://github.com/facebookresearch/dinov2) and
[SigLIP](https://github.com/google-research/big_vision). See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for their licenses.

## 📝 Citation

```bibtex
@article{sheng2026lookahead,
  title   = {Look Ahead Together, Act Locally: Learning a Shared
             Predictive Brain for Multi-Robot Manipulation},
  author  = {Sheng, Yu-Yang and Wu, Chang-Hsun and Wang, Kuei-Chun and
             Chung, Hung-Kai and Huang, Sheng-Yu and Huang, Chi-Pin and
             Wang, Yu-Chiang Frank},
  journal = {arXiv preprint arXiv:2612.45387},
  year    = {2026}
}
```

## License

Code: MIT ([LICENSE](LICENSE)). Third-party components and model weights keep
their own licenses ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
