"""Run the trained Brain once over the dataset and cache its latents.

For every frame this writes ``<output_root>/<task>/<episode>/<t>.npy`` with
shape ``[L, num_images, k, hidden]``: the latent tokens of LM blocks
``--layers`` (default 8,13,18,23) for every view slot. Padded view slots are
zeroed. ``_meta.json`` records the Brain checkpoint and layout; Stage B/C reads
it to size the adapters.

Shard across GPUs with ``--num_shards N --shard_index i`` (independent
processes). Resumable with ``--skip_existing``.
"""

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from brainpolicy.brain.collate import BrainCollator, build_image_transform, gather_latents  # noqa: E402
from brainpolicy.brain.model import DEFAULT_IMAGE_SIZE, Brain  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--brain_ckpt", required=True)
    p.add_argument("--jsonl", required=True)
    p.add_argument("--output_root", required=True)
    p.add_argument("--layers", default="8,13,18,23")
    p.add_argument("--only_task", default=None)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_images", type=int, default=4)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--image_size", type=int, default=DEFAULT_IMAGE_SIZE)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num_workers", type=int, default=12)
    p.add_argument("--prefetch_factor", type=int, default=4)
    p.add_argument("--write_threads", type=int, default=4)
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--shard_index", type=int, default=0)
    p.add_argument("--max_samples", type=int, default=None)
    return p.parse_args()


def latent_path(root, sample):
    episode = sample.get("raw_episode_id", sample.get("episode_id"))
    return os.path.join(root, str(sample["task"]), str(episode), f"{int(sample['timestep'])}.npy")


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_existing_cache(root, meta):
    """Refuse to add to a cache built from a different Brain or layout."""
    path = os.path.join(root, "_meta.json")
    if not os.path.exists(path):
        return
    with open(path) as handle:
        old = json.load(handle)
    keys = ["brain_sha256" if "brain_sha256" in old else "brain_ckpt",
            "extract_layers", "num_images", "k", "drop_global"]
    diff = [key for key in keys if old.get(key) != meta.get(key)]
    if diff:
        raise SystemExit(f"{root} holds latents from a different Brain or layout ({', '.join(diff)}); "
                         "delete it or choose another --output_root")


def write_latent(path, array):
    """Atomic write so an interrupted run never leaves a truncated file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}.npy"
    np.save(tmp, array.astype(np.float32))
    os.replace(tmp, path)


class Rows(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]


def main():
    args = parse_args()
    trained = torch.load(args.brain_ckpt, map_location="cpu", weights_only=False).get("args") or {}
    drop_global = bool(trained.get("drop_global", True))
    for key in ("num_images", "k"):
        if key in trained and getattr(args, key) != trained[key]:
            raise ValueError(f"--{key}={getattr(args, key)} disagrees with the Brain ({trained[key]})")

    brain = Brain(checkpoint_path=None, image_size=args.image_size, num_views=1,
                  attn_implementation="sdpa", torch_dtype=torch.bfloat16)
    for group, (missing, unexpected) in brain.load_checkpoint(args.brain_ckpt, strict=True).items():
        if missing or unexpected:
            raise RuntimeError(f"{group}: missing={missing[:3]} unexpected={unexpected[:3]}")
    brain = brain.to(args.device).eval()

    n = brain.num_layers
    layers = [int(t) if int(t) >= 0 else n + int(t) for t in args.layers.split(",") if t.strip()]
    captured = {}
    for idx in layers:
        brain.layers[idx].register_forward_hook(
            lambda _m, _i, out, idx=idx: captured.__setitem__(idx, out[0] if isinstance(out, tuple) else out))

    meta = {
        "brain_ckpt": os.path.abspath(args.brain_ckpt), "brain_sha256": file_sha256(args.brain_ckpt),
        "jsonl": os.path.abspath(args.jsonl),
        "extract_layer": layers[-1], "extract_layers": layers,
        "num_images": args.num_images, "k": args.k, "latent_dim": brain.hidden_size,
        "drop_global": drop_global, "latent_bidirectional": "sdpa", "backbone": "prismatic",
        "only_task": args.only_task, "updated": datetime.now().isoformat(timespec="seconds"),
    }
    check_existing_cache(args.output_root, meta)
    if args.shard_index == 0:
        os.makedirs(args.output_root, exist_ok=True)
        tmp = os.path.join(args.output_root, f"_meta.json.tmp.{os.getpid()}")
        with open(tmp, "w") as handle:
            json.dump(meta, handle, indent=2)
        os.replace(tmp, os.path.join(args.output_root, "_meta.json"))

    collator = BrainCollator(
        tokenizer=brain.tokenizer,
        image_transform=build_image_transform(brain.vision.data_configs(), args.image_size),
        latent_token_ids=brain.latent_token_ids, patches_per_view=brain.vision.patches_per_view,
        num_images=args.num_images, k=args.k, drop_global=drop_global, load_features=False,
    )

    with open(args.jsonl) as handle:
        samples = [json.loads(line) for line in handle if line.strip()]
    if args.only_task:
        samples = [s for s in samples if s.get("task") == args.only_task]
    samples = samples[args.shard_index::args.num_shards]
    if args.max_samples:
        samples = samples[: args.max_samples]
    if args.skip_existing:
        samples = [s for s in samples if not os.path.exists(latent_path(args.output_root, s))]
    print(f"[cache] shard {args.shard_index}/{args.num_shards}: {len(samples)} frames")

    buckets = {}
    for sample in samples:
        buckets.setdefault(len(collator.view_sources(sample)), []).append(sample)

    writer = ThreadPoolExecutor(max_workers=max(1, args.write_threads))
    pending, written = [], 0
    with torch.no_grad():
        for num_views in sorted(buckets):
            group = buckets[num_views]
            loader = DataLoader(Rows(group), batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers, collate_fn=collator, pin_memory=True,
                                prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None)
            for bi, batch in enumerate(tqdm(loader, desc=f"{num_views} views", dynamic_ncols=True)):
                chunk = group[bi * args.batch_size:(bi + 1) * args.batch_size]
                brain.set_num_views(batch["num_views"])
                captured.clear()
                brain(input_ids=batch["input_ids"].to(args.device),
                      attention_mask=batch["attention_mask"].to(args.device),
                      pixel_values={k: v.to(args.device) for k, v in batch["pixel_values"].items()},
                      latent_mask=batch["latent_mask"].to(args.device))
                positions = batch["latent_positions"].to(args.device)
                valid = batch["valid_view_mask"].to(args.device)
                stacked = torch.stack([
                    gather_latents(captured[idx], positions, args.num_images, args.k)
                    * valid.to(captured[idx].dtype)[:, :, None, None]
                    for idx in layers
                ], dim=1)                                        # [B, L, views, k, D]
                for sample, array in zip(chunk, stacked.to(torch.float32).cpu().numpy()):
                    pending.append(writer.submit(write_latent, latent_path(args.output_root, sample), array))
                    written += 1
                if len(pending) >= max(args.batch_size * 4, 128):
                    for future in pending:
                        future.result()
                    pending.clear()
    for future in pending:
        future.result()
    writer.shutdown(wait=True)
    print(f"[cache] wrote {written} files under {args.output_root}")


if __name__ == "__main__":
    main()
