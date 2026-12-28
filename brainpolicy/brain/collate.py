"""Batch assembly for the Brain: prompt, latent block, image transform, targets.

Sequence layout seen by the tokenizer::

    <|im_start|>system\\n{SYS}<|im_end|>
    <|im_start|>user\\n{instruction}<|im_end|>
    <|im_start|>assistant\\n<START><LATENT> x (num_images*k)<END><|im_end|>

where LATENT / START / END are ``Brain.latent_token_ids["latent"|"start"|"end"]``.

The Brain then splices ``n_views * 256`` patch embeddings in after position 0,
so every mask the loss and the attention depend on is shifted onto the spliced
sequence with ``attention.splice_prefix``.

``image_sequence_len`` is fixed per forward, so all samples in a batch must
have the same number of views (the training sampler buckets by view count).
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from .attention import latent_mask_from_ids, splice_prefix

# The Prismatic Qwen prompt builder's system prompt, verbatim.
SYSTEM_PROMPT = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def build_prompt(instruction: str, latent_start: str, latent: str, latent_end: str) -> str:
    """ChatML prompt whose assistant turn is a single (unexpanded) latent block."""
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{instruction}<|im_end|>\n"
        f"<|im_start|>assistant\n"
        f"{latent_start}{latent}{latent_end}<|im_end|>\n"
    )


def expand_latent_block(input_ids: torch.Tensor, attention_mask: torch.Tensor,
                        start_id: int, end_id: int, latent_id: int,
                        num_latents: int, fill_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Replace whatever sits between ``start_id`` and ``end_id`` by ``num_latents``
    copies of ``latent_id``, per row, then right-pad the batch again.

    Each prompt carries exactly one latent block; anything else is an error.
    """
    rows: List[torch.Tensor] = []
    for b in range(input_ids.shape[0]):
        ids = input_ids[b][attention_mask[b] == 1]
        starts = (ids == start_id).nonzero(as_tuple=True)[0]
        ends = (ids == end_id).nonzero(as_tuple=True)[0]
        if len(starts) != 1 or len(ends) != 1 or int(starts[0]) >= int(ends[0]):
            raise ValueError(f"row {b}: expected exactly one latent block, "
                             f"found starts={starts.tolist()} ends={ends.tolist()}")
        s, e = int(starts[0]), int(ends[0])
        rows.append(torch.cat([ids[: s + 1], ids.new_full((num_latents,), latent_id), ids[e:]]))

    width = max(row.numel() for row in rows)
    out_ids = input_ids.new_full((len(rows), width), int(fill_id))
    out_mask = input_ids.new_zeros((len(rows), width))
    for b, row in enumerate(rows):
        out_ids[b, : row.numel()] = row
        out_mask[b, : row.numel()] = 1
    return out_ids, out_mask


def latent_positions(input_ids: torch.Tensor, start_id: int, latent_id: int) -> torch.Tensor:
    """1 at every ``latent_id`` that follows the first ``start_id`` in its row."""
    after_start = (input_ids == start_id).long().cumsum(dim=1) > 0
    return ((input_ids == latent_id) & after_start).to(input_ids.dtype)


def gather_latents(hidden_states: torch.Tensor, positions: torch.Tensor,
                   num_images: int, k: int) -> torch.Tensor:
    """``[B, S, H]`` -> ``[B, num_images, k, H]``.

    The output for the latent token at position ``p`` is the hidden state at
    ``p - 1`` (the state that predicts that token). ``positions`` lives on the
    spliced sequence, like ``hidden_states``.
    """
    batch, seq_len, hidden = hidden_states.shape
    if positions.shape[1] != seq_len:
        raise ValueError(f"positions has length {positions.shape[1]}, hidden {seq_len}")
    select = positions[:, 1:].to(hidden_states.device) != 0
    counts = select.sum(dim=1)
    if not torch.all(counts == num_images * k):
        raise ValueError(f"expected {num_images * k} latent tokens per row, got {counts.tolist()}")
    return hidden_states[:, :-1, :][select].reshape(batch, num_images, k, hidden)


class DinoSigLIPImageTransform:
    def __init__(self, dino_transform, siglip_transform):
        self.dino_transform = dino_transform
        self.siglip_transform = siglip_transform

    def __call__(self, image: Image.Image) -> Dict[str, torch.Tensor]:
        return {"dino": self.dino_transform(image), "siglip": self.siglip_transform(image)}


def build_image_transform(data_configs: Dict[str, dict], image_size: int) -> DinoSigLIPImageTransform:
    """Prismatic's ``resize-naive`` preprocessing: squash to a square, then
    each tower's own normalization."""
    import timm
    from torchvision.transforms import Compose, Resize

    transforms = {}
    for key, cfg in data_configs.items():
        base = timm.data.create_transform(**cfg, is_training=False)
        if not isinstance(base, Compose) or not isinstance(base.transforms[0], Resize):
            raise RuntimeError(f"unexpected timm transform for {key}: {base}")
        transforms[key] = Compose([
            Resize((image_size, image_size), interpolation=base.transforms[0].interpolation),
            *base.transforms[1:],
        ])
    return DinoSigLIPImageTransform(transforms["dino"], transforms["siglip"])


def load_padded_feature(feature_dir: str, idx, max_views: int = 4,
                        filename: str = "vggt.npz") -> Tuple[torch.Tensor, torch.Tensor]:
    """Geometry target ``[max_views, tokens, dim]`` and its ``[max_views]`` valid mask.

    Real views are placed at the slots given by the npz's ``valid_view_mask``
    (or ``supervised_slot_indices``); the rest are zero and masked out.
    """
    data = np.load(os.path.join(feature_dir, str(idx), filename))
    feature = data["feature"]
    if feature.ndim == 4:
        feature = feature.squeeze(0)
    if feature.ndim == 2:
        feature = feature[None, ...]
    view_count, token_count, dim = feature.shape
    padded = np.zeros((max_views, token_count, dim), dtype=feature.dtype)
    valid = np.zeros((max_views,), dtype=np.float32)
    if "valid_view_mask" in data:
        slots = np.nonzero(np.asarray(data["valid_view_mask"], dtype=np.float32).reshape(-1)[:max_views] > 0)[0]
    elif "supervised_slot_indices" in data:
        slots = np.asarray(data["supervised_slot_indices"], dtype=np.int64).reshape(-1)
        slots = slots[(slots >= 0) & (slots < max_views)]
    else:
        slots = np.arange(min(view_count, max_views), dtype=np.int64)
    usable = min(view_count, len(slots))
    if usable > 0:
        padded[slots[:usable]] = feature[:usable]
        valid[slots[:usable]] = 1.0
    return torch.from_numpy(padded), torch.from_numpy(valid)


class BrainCollator:
    """Builds Brain batches from jsonl rows (training/caching) or live frames (eval).

    Per batch: ``input_ids``/``attention_mask`` (text level), ``pixel_values``
    ``{"dino"|"siglip": [B, T, 3, H, W]}``, ``num_views``, ``latent_positions`` and
    ``latent_mask`` (both on the spliced sequence), ``valid_view_mask``, ``idx``,
    and, when ``feature_dir`` is given, the alignment target ``feature_3d``.
    """

    def __init__(self, tokenizer, image_transform, latent_token_ids: Dict[str, int],
                 patches_per_view: int, feature_dir: Optional[str] = None,
                 num_images: int = 4, k: int = 4, drop_global: bool = True,
                 load_features: bool = True, feature_filename: str = "vggt.npz"):
        self.tokenizer = tokenizer
        self.image_transform = image_transform
        self.latent_ids = latent_token_ids
        self.patches_per_view = int(patches_per_view)
        self.feature_dir = feature_dir
        self.num_images = int(num_images)
        self.k = int(k)
        self.num_latents = self.num_images * self.k
        self.drop_global = bool(drop_global)
        self.load_features = bool(load_features)
        self.feature_filename = feature_filename
        if self.load_features and feature_dir is None:
            raise ValueError("feature_dir is required unless load_features=False")
        self._latent_str = tokenizer.convert_ids_to_tokens(latent_token_ids["latent"])
        self._start_str = tokenizer.convert_ids_to_tokens(latent_token_ids["start"])
        self._end_str = tokenizer.convert_ids_to_tokens(latent_token_ids["end"])
        self.fill_id = (tokenizer.pad_token_id if tokenizer.pad_token_id is not None
                        else tokenizer.convert_tokens_to_ids("<|endoftext|>"))

    def view_sources(self, sample) -> list:
        """The sample's views with the global camera removed when ``drop_global``."""
        views = list(sample["image_input"])
        if self.drop_global:
            gvi = sample.get("global_view_index")
            if gvi is not None and 0 <= int(gvi) < len(views):
                views.pop(int(gvi))
        return views

    def load_view_image(self, source) -> Image.Image:
        """A view is a file path (training/caching) or a PIL image (eval)."""
        if isinstance(source, Image.Image):
            return source
        return Image.open(source).convert("RGB")

    def __call__(self, samples) -> Dict[str, object]:
        views_per_sample = [self.view_sources(s) for s in samples]
        counts = {len(v) for v in views_per_sample}
        if len(counts) != 1:
            raise ValueError(f"a batch must have one view count, got {sorted(counts)}")
        num_views = counts.pop()

        texts = [build_prompt(s["text_input"], self._start_str, self._latent_str, self._end_str)
                 for s in samples]
        encoded = self.tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        start_id = self.latent_ids["start"]
        latent_id = self.latent_ids["latent"]
        input_ids, attention_mask = expand_latent_block(
            encoded["input_ids"], encoded["attention_mask"], start_id,
            self.latent_ids["end"], latent_id, self.num_latents, self.fill_id,
        )
        prefix_len = num_views * self.patches_per_view
        positions = splice_prefix(latent_positions(input_ids, start_id, latent_id), prefix_len)
        latent_mask = splice_prefix(latent_mask_from_ids(input_ids, latent_id, attention_mask), prefix_len)

        pixel_values = {"dino": [], "siglip": []}
        for views in views_per_sample:
            per_view = {"dino": [], "siglip": []}
            for source in views:
                transformed = self.image_transform(self.load_view_image(source))
                per_view["dino"].append(transformed["dino"])
                per_view["siglip"].append(transformed["siglip"])
            for key in pixel_values:
                pixel_values[key].append(torch.stack(per_view[key], dim=0))
        pixel_values = {key: torch.stack(value, dim=0) for key, value in pixel_values.items()}

        batch: Dict[str, object] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "num_views": num_views,
            "latent_positions": positions,
            "latent_mask": latent_mask,
            "idx": [s.get("idx") for s in samples],
        }
        if not self.load_features:
            masks = []
            for sample in samples:
                mask = torch.zeros(self.num_images, dtype=torch.float32)
                slots = sample.get("supervised_slot_indices")
                if slots is None:
                    raw = sample.get("valid_view_mask")
                    slots = ([i for i, v in enumerate(raw) if v] if raw is not None
                             else range(self.num_images))
                for slot in slots:
                    if 0 <= int(slot) < self.num_images:
                        mask[int(slot)] = 1.0
                masks.append(mask)
            batch["valid_view_mask"] = torch.stack(masks, dim=0)
            return batch

        features, masks = [], []
        for idx in batch["idx"]:
            feature, valid = load_padded_feature(self.feature_dir, idx, self.num_images,
                                                 self.feature_filename)
            features.append(feature)
            masks.append(valid)
        batch["feature_3d"] = torch.stack(features, dim=0)
        batch["valid_view_mask"] = torch.stack(masks, dim=0)
        return batch
