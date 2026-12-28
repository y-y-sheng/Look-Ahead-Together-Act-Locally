# Training details

## Brain (stage 1) -- `scripts/train_brain.py`

| | |
|---|---|
| backbone | Prismatic: DINOv2 ViT-L/14-reg4 + SigLIP SO400M/14 (frozen) -> MLP projector -> Qwen2.5-0.5B |
| input | the agents' views at time t (global camera dropped), 224x224, up to 4 views |
| latent tokens | 4 view slots x 4 tokens, bidirectional attention among latent tokens |
| target | VGGT final-block tokens of the frame at t+8 (padded to the episode end); all views of that frame (incl. the global camera) are fed to VGGT at 224 px -- not VGGT's default 518 px -- giving 261 x 2048 per agent view |
| alignment | latents of LM blocks 8/13/18/23 concatenated on the token axis (16 tokens) -> 2-layer Transformer decoder (width 896, 8 heads) + linear to 2048; masked squared error, weight 5e-4 |
| trained | projector and LM (blocks after the deepest supervised block, final norm and embeddings frozen) |
| optimization | AdamW, lr 1e-4, weight decay 0.01, 10 warmup steps, grad-norm clip 1.0, bf16 |
| schedule | 50 epochs, global batch 256 (64 per GPU x 4), batches bucketed by view count |

## Action Experts -- `scripts/train_stage_a.py`, `scripts/train_expert.py`

| | |
|---|---|
| policy | conditional 1D U-Net (down dims 256/512/1024, kernel 5), DDPM with 100 steps, epsilon prediction, squared-cosine schedule |
| observation | own camera 240x320 (ResNet-18 with GroupNorm, from scratch) and 9-d joint positions, last 3 steps; the last 2 enter the conditioning |
| conditioning | [img(t-1), img(t), instruction, qpos(t-1), qpos(t)] = 402-d, FiLM |
| actions | 8-d joint targets, horizon 16; `action_pred[2:10]` executed per decision |
| adapters | 12 sites, width 128, 4 heads, guidance = 16 Brain tokens (896-d) of the arm's slot, LayerNorm on both sides, zero-initialized output |
| optimization | AdamW, lr 1e-4, weight decay 1e-6, batch 256, EMA (power 0.75, max 0.9999); evaluation uses the EMA weights |
| Stage A | all weights, 200 epochs, per-sample instruction embedding |
| Stage B | adapters only (expert frozen, eval mode), 50 epochs, from Stage A's EMA weights with the arm's own normalizer and instruction |
| Stage C | expert + adapters, 150 more epochs; optimizer state restarts at the B->C transition |

### Released ThreeRobotsStackCube experts

The released ThreeRobotsStackCube experts were produced by a variant of the
schedule above: Stage B (50 epochs) and 100 epochs of Stage C at batch 256,
then 50 more Stage-C epochs at batch 1024 with checkpoint selection on a
held-out set of 20 freshly collected episodes. The selected checkpoint was the
final one (cumulative epoch 200) for all three arms. `run/05_experts.sh` trains
this task with the same recipe as the other five.
