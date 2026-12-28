"""Stage 1: train the 3D Brain.

The Brain reads the multi-view observation at time t and emits 16 latent
tokens (4 view slots x k=4). The latents of LM blocks 8/13/18/23 are
concatenated on the token axis, decoded by a small Transformer, and regressed
onto the 3D teacher's (VGGT) features of the observation at t+N (N=8). Only
the projector and the LM blocks up to the deepest supervised one are trained.

    torchrun --nproc_per_node=4 scripts/train_brain.py \
        --data_path $DATA_ROOT/eval6_future8.jsonl --feature_dir $DATA_ROOT/vggt_future8 \
        --prismatic_ckpt $MODELS_ROOT/pretrained/prism-qwen25-extra-dinosiglip-224px-0_5b/checkpoints/<step>.pt \
        --save_model_path $MODELS_ROOT/brain
"""

import argparse
import json
import logging
import os
import random
import shutil
import sys
import time
from collections import Counter

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from brainpolicy.brain.collate import BrainCollator, build_image_transform, gather_latents  # noqa: E402
from brainpolicy.brain.decoder import AlignmentHead  # noqa: E402
from brainpolicy.brain.model import DEFAULT_IMAGE_SIZE, Brain  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", required=True, help="future-target jsonl")
    p.add_argument("--feature_dir", required=True, help="per-sample VGGT feature root (vggt.npz)")
    p.add_argument("--save_model_path", required=True)
    p.add_argument("--prismatic_ckpt", required=True,
                   help="Prismatic Qwen2.5-0.5B + DINOv2/SigLIP checkpoint (.pt)")
    p.add_argument("--llm_id", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--cache_dir", default=None)
    p.add_argument("--log_file", default=None)
    p.add_argument("--resume_checkpoint", default=None)
    p.add_argument("--resume_lr", type=float, default=None,
                   help="Override the LR restored from --resume_checkpoint.")

    p.add_argument("--num_images", type=int, default=4, help="view slots")
    p.add_argument("--k", type=int, default=4, help="latent tokens per view slot")
    p.add_argument("--image_size", type=int, default=DEFAULT_IMAGE_SIZE)
    p.add_argument("--no_drop_global", dest="drop_global", action="store_false",
                   help="Feed the global camera too (the release drops it).")
    p.add_argument("--align_layers", default="8,13,18,23",
                   help="LM blocks whose latents are concatenated for the alignment loss.")
    p.add_argument("--target_tokens", type=int, default=261, help="VGGT tokens per view")
    p.add_argument("--target_dim", type=int, default=2048, help="VGGT feature width")
    p.add_argument("--decoder_layers", type=int, default=2)
    p.add_argument("--decoder_heads", type=int, default=8)
    p.add_argument("--align_loss_weight", type=float, default=0.0005)

    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--batch_size", type=int, default=64, help="per GPU")
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_steps", type=int, default=10)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--num_workers", type=int, default=12)
    p.add_argument("--prefetch_factor", type=int, default=4)
    p.add_argument("--sampler_seed", type=int, default=42)
    p.add_argument("--logging_steps", type=int, default=50)
    p.add_argument("--save_epochs", type=int, default=1)
    p.add_argument("--save_total_limit", type=int, default=3)
    p.add_argument("--wandb_project", default=None, help="Log to Weights & Biases when set.")
    args = p.parse_args()
    args.align_layers = [int(x) for x in args.align_layers.split(",") if x.strip()]
    args.latent_bidirectional = "sdpa"
    return args


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# -- data ------------------------------------------------------------------

class JsonlDataset(Dataset):
    def __init__(self, path):
        with open(path) as handle:
            self.rows = [json.loads(line) for line in handle if line.strip()]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]


def view_count(row, drop_global: bool) -> int:
    n = len(row["image_input"])
    gvi = row.get("global_view_index", -1)
    if drop_global and gvi is not None and 0 <= int(gvi) < n:
        n -= 1
    return n


class ViewCountBucketSampler(Sampler):
    """Every per-GPU batch has one view count (the Brain's sequence length is
    fixed per forward). Rank-aware; bucket leftovers that cannot fill a global
    batch are dropped."""

    def __init__(self, view_counts, batch_size, num_replicas=1, rank=0, seed=42):
        self.batch_size, self.num_replicas, self.rank, self.seed = batch_size, num_replicas, rank, seed
        self.epoch = 0
        self.buckets = {}
        for i, c in enumerate(view_counts):
            self.buckets.setdefault(int(c), []).append(i)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        global_bs = self.batch_size * self.num_replicas
        batches = []
        for vc in sorted(self.buckets):
            pool = list(self.buckets[vc])
            rng.shuffle(pool)
            batches += [pool[i * global_bs:(i + 1) * global_bs] for i in range(len(pool) // global_bs)]
        rng.shuffle(batches)
        out = []
        for batch in batches:
            out.extend(batch[self.rank * self.batch_size:(self.rank + 1) * self.batch_size])
        return iter(out)

    def __len__(self):
        global_bs = self.batch_size * self.num_replicas
        return sum(len(v) // global_bs for v in self.buckets.values()) * self.batch_size


# -- model -----------------------------------------------------------------

def alignment_loss(decoded, target, valid_view_mask):
    """Squared error summed over features, masked to real views, averaged over
    (valid views x tokens)."""
    target = target.to(device=decoded.device, dtype=decoded.dtype)
    mask = valid_view_mask.to(device=decoded.device, dtype=decoded.dtype)
    err = ((decoded - target.detach()) ** 2).sum(dim=-1) * mask.unsqueeze(-1)
    return err.sum() / (mask.sum() * err.shape[-1]).clamp_min(1.0)


class BrainAligner(nn.Module):
    """Brain + alignment head, with forward hooks on the supervised blocks."""

    def __init__(self, brain, head, args):
        super().__init__()
        self.brain = brain
        self.head = head
        self.args = args
        self._captured = [None] * len(args.align_layers)
        self._handles = [brain.layers[layer].register_forward_hook(self._capture(i))
                         for i, layer in enumerate(args.align_layers)]

    def _capture(self, slot):
        def hook(_module, _inputs, output):
            self._captured[slot] = output[0] if isinstance(output, tuple) else output
        return hook

    def remove_hooks(self):
        for handle in self._handles:
            handle.remove()

    def forward(self, batch):
        self._captured = [None] * len(self._captured)
        self.brain.set_num_views(batch["num_views"])
        device = next(self.brain.llm.parameters()).device
        self.brain(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            pixel_values={k: v.to(device) for k, v in batch["pixel_values"].items()},
            latent_mask=batch["latent_mask"].to(device),
        )
        positions = batch["latent_positions"].to(device)
        n, k = self.args.num_images, self.args.k
        groups = [gather_latents(state, positions, n, k) for state in self._captured]
        batch_size = groups[0].shape[0]
        decoded = self.head([g.reshape(-1, k, g.shape[-1]) for g in groups])
        decoded = decoded.view(batch_size, n, decoded.shape[-2], decoded.shape[-1])
        raw = alignment_loss(decoded, batch["feature_3d"], batch["valid_view_mask"].to(device))
        loss = raw * self.args.align_loss_weight
        return loss, {"train/align_loss_raw": float(raw.detach()), "train/align_loss": float(loss.detach())}


# -- runtime ---------------------------------------------------------------

def setup_distributed():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank, world, local = (int(os.environ[k]) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
        torch.cuda.set_device(local)
        dist.init_process_group(backend="nccl", rank=rank, world_size=world,
                                device_id=torch.device(f"cuda:{local}"))
        return rank, world, local, True
    return 0, 1, 0, False


def unwrap(model):
    return model.module if hasattr(model, "module") else model


def save_state(path, model, optimizer, scheduler, args, epoch, global_step):
    core = unwrap(model)
    core.brain.save(path, extra={
        "heads": core.head.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "args": vars(args),
        "epoch": epoch,
        "global_step": global_step,
    })


def load_state(path, model, optimizer, scheduler):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    core = unwrap(model)
    for group, (missing, unexpected) in core.brain.load_checkpoint(path, strict=True).items():
        if missing or unexpected:
            raise RuntimeError(f"resume {group}: missing={missing[:3]} unexpected={unexpected[:3]}")
    core.head.load_state_dict(payload["heads"])
    if "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    if "scheduler" in payload:
        scheduler.load_state_dict(payload["scheduler"])
    return int(payload.get("epoch", 0)), int(payload.get("global_step", 0))


def main():
    args = parse_args()
    rank, world_size, local_rank, distributed = setup_distributed()
    seed_everything(42)
    if rank == 0:
        handlers = [logging.StreamHandler()]
        if args.log_file:
            os.makedirs(os.path.dirname(os.path.abspath(args.log_file)), exist_ok=True)
            handlers.append(logging.FileHandler(args.log_file, mode="a"))
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=handlers)
        logging.info(args)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    brain = Brain(checkpoint_path=args.prismatic_ckpt, llm_id=args.llm_id, image_size=args.image_size,
                  num_views=1, attn_implementation="sdpa", torch_dtype=torch.bfloat16,
                  cache_dir=args.cache_dir).to(device)
    n_layers = brain.num_layers
    args.align_layers = [l if l >= 0 else n_layers + l for l in args.align_layers]
    if len(set(args.align_layers)) != len(args.align_layers) or max(args.align_layers) != n_layers - 1:
        raise ValueError(f"--align_layers must be distinct and include the last block ({n_layers - 1})")
    head = AlignmentHead(len(args.align_layers), args.k, brain.hidden_size, args.target_tokens,
                         args.target_dim, depth=args.decoder_layers,
                         heads=args.decoder_heads).to(device=device, dtype=torch.bfloat16)
    stats = brain.freeze_for_alignment(max(args.align_layers))
    if rank == 0:
        logging.info(f"[align] blocks {args.align_layers} -> {len(args.align_layers) * args.k} "
                     f"tokens -> {args.target_tokens}x{args.target_dim}")
        logging.info(f"[freeze] trainable={stats['trainable']:,} total={stats['total']:,}")

    model = BrainAligner(brain, head, args).to(device)
    if distributed and world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    dataset = JsonlDataset(args.data_path)
    counts = [view_count(row, args.drop_global) for row in dataset.rows]
    if rank == 0:
        logging.info(f"[data] {len(dataset)} samples; views {sorted(Counter(counts).items())}")
    collator = BrainCollator(
        tokenizer=brain.tokenizer,
        image_transform=build_image_transform(brain.vision.data_configs(), args.image_size),
        latent_token_ids=brain.latent_token_ids, patches_per_view=brain.vision.patches_per_view,
        feature_dir=args.feature_dir, num_images=args.num_images, k=args.k,
        drop_global=args.drop_global,
    )
    sampler = ViewCountBucketSampler(counts, args.batch_size, num_replicas=world_size, rank=rank,
                                     seed=args.sampler_seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, collate_fn=collator,
                        num_workers=args.num_workers, pin_memory=True,
                        persistent_workers=args.num_workers > 0,
                        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
                        drop_last=False)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (step + 1) / max(1, args.warmup_steps)))

    wandb_run = None
    if rank == 0 and args.wandb_project:
        import wandb
        wandb_run = wandb.init(project=args.wandb_project, config=vars(args))
    if rank == 0:
        os.makedirs(args.save_model_path, exist_ok=True)

    start_epoch, global_step = 0, 0
    if args.resume_checkpoint:
        start_epoch, global_step = load_state(args.resume_checkpoint, model, optimizer, scheduler)
        if args.resume_lr is not None:
            # LambdaLR multiplies base_lrs, so both must be overridden.
            for group in optimizer.param_groups:
                group["lr"] = args.resume_lr
                if "initial_lr" in group:
                    group["initial_lr"] = args.resume_lr
            scheduler.base_lrs = [args.resume_lr] * len(scheduler.base_lrs)
        if rank == 0:
            logging.info(f"[resume] {args.resume_checkpoint}: epoch {start_epoch}, step {global_step}")

    stop = False
    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        model.train()
        running, seen, t0 = 0.0, 0, time.time()
        epoch_sum, epoch_batches = 0.0, 0
        for step, batch in enumerate(tqdm(loader, desc=f"ep{epoch}", disable=rank != 0, dynamic_ncols=True)):
            loss, logs = model(batch)
            (loss / args.gradient_accumulation_steps).backward()
            if (step + 1) % args.gradient_accumulation_steps == 0:
                if args.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
            running += logs["train/align_loss"]
            seen += 1
            epoch_sum += logs["train/align_loss"]
            epoch_batches += 1
            if rank == 0 and global_step and global_step % args.logging_steps == 0:
                rate = seen * args.batch_size * world_size / max(time.time() - t0, 1e-6)
                logging.info(f"[train] step={global_step} loss={running / max(seen, 1):.4f} "
                             f"lr={optimizer.param_groups[0]['lr']:.2e} samples/s={rate:.1f}")
                if wandb_run is not None:
                    wandb_run.log({**logs, "train/loss": running / max(seen, 1)}, step=global_step)
                running, seen, t0 = 0.0, 0, time.time()
            if 0 < args.max_steps <= global_step:
                stop = True
                break

        stats = torch.tensor([epoch_sum, float(epoch_batches)], dtype=torch.float64, device=device)
        if distributed:
            dist.all_reduce(stats)
        if rank == 0:
            logging.info(f"[epoch] {epoch + 1}: mean_loss={(stats[0] / stats[1].clamp_min(1)).item():.6f}")
            if args.save_epochs > 0 and (epoch + 1) % args.save_epochs == 0:
                out = os.path.join(args.save_model_path, f"epoch_{epoch + 1:03d}.pt")
                save_state(out, model, optimizer, scheduler, args, epoch + 1, global_step)
                latest = os.path.join(args.save_model_path, "latest.pt")
                shutil.copyfile(out, f"{latest}.tmp")
                os.replace(f"{latest}.tmp", latest)
                logging.info(f"[save] {out}")
                if args.save_total_limit > 0:
                    old = sorted(f for f in os.listdir(args.save_model_path)
                                 if f.startswith("epoch_") and f.endswith(".pt"))
                    for stale in old[:-args.save_total_limit]:
                        os.remove(os.path.join(args.save_model_path, stale))
        if stop:
            break

    if distributed:
        dist.barrier()
    unwrap(model).remove_hooks()
    if wandb_run is not None:
        wandb_run.finish()
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
