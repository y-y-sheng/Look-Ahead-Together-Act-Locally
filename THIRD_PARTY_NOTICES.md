# Third-party notices

## Code included in this repository

| component | location | license |
|---|---|---|
| RoboFactory | `third_party/RoboFactory/` | MIT, see `third_party/RoboFactory/LICENSE` |
| Diffusion Policy (as shipped inside RoboFactory) | `third_party/RoboFactory/robofactory/policy/Diffusion-Policy/` | MIT |

Local modifications to RoboFactory: `robofactory/configs/table/three_robots_stack_cube_v2.yaml`
(added: one camera viewpoint per agent) and `robofactory/tasks/take_photo.py`
(two debug `print` calls commented out).

## Models and data used (downloaded, not redistributed here)

| component | used for | license |
|---|---|---|
| Stanford-ILIAD/prism-qwen25-extra-dinosiglip-224px-0_5b | Brain initialization | MIT |
| Qwen/Qwen2.5-0.5B | Brain language model / tokenizer | Apache-2.0 |
| timm DINOv2 ViT-L/14 reg4, SigLIP SO400M/14 | frozen Brain vision towers | Apache-2.0 |
| google/siglip2-so400m-patch14-224 (text tower) | frozen instruction embeddings | Apache-2.0 |
| VGGT code (facebookresearch/vggt) | computing alignment targets (preprocessing) | VGGT License |
| facebook/VGGT-1B weights | computing alignment targets (preprocessing) | CC-BY-NC-4.0 |
| FACEONG/RoboFactory_Dataset | demonstrations for 4 tasks + Stage A | MIT |

The released Brain was trained to predict features produced by VGGT-1B,
whose weights are licensed for non-commercial use only. Review those terms
before any commercial use of the released Brain checkpoint.
