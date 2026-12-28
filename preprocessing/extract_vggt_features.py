"""Extract VGGT features: the Brain's 3D alignment targets.

For every row of an idx jsonl, all of the row's views (including the global
camera, for reconstruction context) are run through VGGT's aggregator; the
final block's tokens of the supervised (per-agent) views are saved. Views are fed
at 224 px (see ``load_views``):

    <output_dir>/<idx>/vggt.npz
        feature                  [1, num_supervised_views, 261, 2048]
        valid_view_mask          [4]
        supervised_view_indices, supervised_slot_indices, global_view_index, ps_idx

    python preprocessing/extract_vggt_features.py --jsonl <idx.jsonl> --output_dir <dir> \
        [--num_shards N --shard_id i]

Requires the official VGGT package (``pip install git+https://github.com/facebookresearch/vggt``)
and the ``facebook/VGGT-1B`` weights from the Hugging Face Hub.
"""

import argparse
import json
import os

import numpy as np
import torch
from tqdm import tqdm
from PIL import Image
from torchvision.transforms import functional as TF
from vggt.models.vggt import VGGT

# The Brain's targets are VGGT features of 224-px views (16 x 16 patches + 5
# special tokens = 261 tokens per view), not VGGT's default 518-px input.
VIEW_SIZE = 224


def load_views(paths, size=VIEW_SIZE):
    """Views -> ``[N, 3, H, W]`` in [0, 1] at width ``size``.

    Width is resized to ``size`` (bicubic) with the height rounded to a multiple
    of 14 and center-cropped to ``size`` if taller; views of different shapes
    are padded with 1.0. The converted views are already 224x224, so for them
    this is a plain to-tensor.
    """
    views = []
    for path in paths:
        img = Image.open(path)
        if img.mode == "RGBA":
            img = Image.alpha_composite(Image.new("RGBA", img.size, (255, 255, 255, 255)), img)
        img = img.convert("RGB")
        width, height = img.size
        new_height = round(height * (size / width) / 14) * 14
        tensor = TF.to_tensor(img.resize((size, new_height), Image.Resampling.BICUBIC))
        if new_height > size:
            top = (new_height - size) // 2
            tensor = tensor[:, top:top + size, :]
        views.append(tensor)
    max_h = max(v.shape[1] for v in views)
    max_w = max(v.shape[2] for v in views)
    padded = []
    for v in views:
        dh, dw = max_h - v.shape[1], max_w - v.shape[2]
        if dh or dw:
            v = torch.nn.functional.pad(v, (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2), value=1.0)
        padded.append(v)
    return torch.stack(padded)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--jsonl", required=True, help="idx jsonl from convert_demos.py")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--model", default="facebook/VGGT-1B", help="Hugging Face model id")
    p.add_argument("--checkpoint", default=None,
                   help="Local VGGT state-dict .pt to load instead of --model (offline use).")
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--shard_id", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def supervised_view_indices(entry):
    if "supervised_view_indices" in entry:
        return [int(i) for i in entry["supervised_view_indices"]]
    gvi = entry.get("global_view_index")
    return [i for i in range(len(entry["image_input"])) if i != gvi]


def valid_view_mask(entry, view_count):
    if "valid_view_mask" in entry:
        mask = np.asarray(entry["valid_view_mask"], dtype=np.float32).reshape(-1)
        if mask.shape[0] >= 4:
            return mask[:4]
    mask = np.zeros((4,), dtype=np.float32)
    mask[: min(view_count, 4)] = 1.0
    return mask


def main():
    args = parse_args()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = (torch.bfloat16 if torch.cuda.is_available()
             and torch.cuda.get_device_capability()[0] >= 8 else torch.float16)

    with open(args.jsonl, encoding="utf-8") as handle:
        lines = [line for line in handle if line.strip()]
    lines = lines[args.shard_id::args.num_shards]
    print(f"[vggt] {args.jsonl}: shard {args.shard_id}/{args.num_shards}, {len(lines)} rows")
    if not lines:
        return
    os.makedirs(args.output_dir, exist_ok=True)
    if args.checkpoint:
        model = VGGT()
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    else:
        model = VGGT.from_pretrained(args.model)
    model = model.to(device).eval()

    for line in tqdm(lines, desc="VGGT features"):
        entry = json.loads(line)
        save_path = os.path.join(args.output_dir, str(entry["idx"]), "vggt.npz")
        if os.path.exists(save_path) and not args.overwrite:
            continue
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        supervised = supervised_view_indices(entry)
        images = load_views(entry["image_input"]).to(device).to(dtype).unsqueeze(0)
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=torch.cuda.is_available(), dtype=dtype):
            tokens, ps_idx = model.aggregator(images)
        gvi = entry.get("global_view_index")
        tmp = f"{save_path}.tmp.{os.getpid()}.npz"
        np.savez_compressed(
            tmp,
            feature=tokens[-1][:, supervised].cpu().numpy(),
            ps_idx=ps_idx.cpu().numpy() if isinstance(ps_idx, torch.Tensor) else ps_idx,
            valid_view_mask=valid_view_mask(entry, len(supervised)),
            supervised_view_indices=np.asarray(supervised, dtype=np.int64),
            supervised_slot_indices=np.asarray(
                entry.get("supervised_slot_indices", list(range(len(supervised)))), dtype=np.int64),
            global_view_index=-1 if gvi is None else int(gvi),
        )
        os.replace(tmp, save_path)


if __name__ == "__main__":
    main()
