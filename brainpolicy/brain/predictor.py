"""Closed-loop Brain inference: live camera frames -> per-layer latent tokens.

Batch assembly is the same ``BrainCollator`` used for training and caching;
only the image source differs. Training images were stored as
``LANCZOS -> 224x224 -> JPEG q95`` files, so live frames go through the same
resize and a JPEG round trip before the towers' own transform. (Measured:
with the round trip, live latents match the cache at cosine 0.9997; without
it, 0.95.)
"""

from __future__ import annotations

import io
import os
from typing import List, Sequence

import numpy as np
import torch
from PIL import Image

from .collate import BrainCollator, build_image_transform, gather_latents
from .model import DEFAULT_IMAGE_SIZE, Brain

TRAIN_RESIZE_FILTER = Image.LANCZOS
TRAIN_JPEG_QUALITY = 95


class BrainPredictor:
    """Predicts ``[len(layers), num_images, k, hidden]`` from one timestep's views."""

    def __init__(self, brain_ckpt: str, layers: Sequence[int], device: str = "cuda:0",
                 task_text: str = "", num_images: int = 4, k: int = 4,
                 drop_global: bool = True, image_size: int = DEFAULT_IMAGE_SIZE,
                 jpeg_roundtrip: bool = True, torch_dtype=torch.bfloat16):
        if not os.path.isfile(brain_ckpt):
            raise FileNotFoundError(f"brain checkpoint not found: {brain_ckpt}")
        self.device = torch.device(device)
        self.task_text = task_text
        self.num_images = int(num_images)
        self.k = int(k)
        self.image_size = int(image_size)
        self.jpeg_roundtrip = bool(jpeg_roundtrip)

        trained = torch.load(brain_ckpt, map_location="cpu", weights_only=False).get("args") or {}
        for key, value in (("num_images", self.num_images), ("k", self.k),
                           ("drop_global", bool(drop_global))):
            if key in trained and trained[key] != value:
                raise ValueError(f"{key}={value!r} disagrees with the Brain's training value {trained[key]!r}")
        if trained.get("latent_bidirectional", "sdpa") != "sdpa":
            raise ValueError("this release supports Brains trained with bidirectional latents (sdpa)")

        self.brain = Brain(checkpoint_path=None, image_size=self.image_size, num_views=1,
                           attn_implementation="sdpa", torch_dtype=torch_dtype)
        report = self.brain.load_checkpoint(brain_ckpt, strict=True)
        for group, (missing, unexpected) in report.items():
            if missing or unexpected:
                raise RuntimeError(f"{group}: incomplete load (missing={missing[:3]} unexpected={unexpected[:3]})")
        self.brain = self.brain.to(self.device).eval()

        n = self.brain.num_layers
        self.layers = [int(l) if int(l) >= 0 else n + int(l) for l in layers]
        if any(not 0 <= l < n for l in self.layers):
            raise ValueError(f"layers {list(layers)} out of range for a {n}-block Brain")
        self._captured = {}
        for idx in dict.fromkeys(self.layers):
            self.brain.layers[idx].register_forward_hook(self._make_hook(idx))

        self.collator = BrainCollator(
            tokenizer=self.brain.tokenizer,
            image_transform=build_image_transform(self.brain.vision.data_configs(), self.image_size),
            latent_token_ids=self.brain.latent_token_ids,
            patches_per_view=self.brain.vision.patches_per_view,
            num_images=self.num_images, k=self.k, drop_global=bool(drop_global),
            load_features=False,
        )
        self.hidden_size = self.brain.hidden_size

    def _make_hook(self, idx):
        def hook(_module, _inputs, output):
            self._captured[idx] = output[0] if isinstance(output, tuple) else output
        return hook

    def _to_train_distribution(self, array: np.ndarray) -> Image.Image:
        image = Image.fromarray(array).convert("RGB")
        if image.size != (self.image_size, self.image_size):
            image = image.resize((self.image_size, self.image_size), TRAIN_RESIZE_FILTER)
        if self.jpeg_roundtrip:
            buf = io.BytesIO()
            image.save(buf, format="JPEG", quality=TRAIN_JPEG_QUALITY)
            buf.seek(0)
            image = Image.open(buf).convert("RGB")
        return image

    @torch.no_grad()
    def predict(self, images: Sequence[np.ndarray]) -> np.ndarray:
        """``images``: the agents' HxWx3 uint8 views in agent order (no global view).

        Padded view slots are not zeroed here; each arm reads only its own slot.
        """
        views: List[Image.Image] = [self._to_train_distribution(a) for a in images]
        sample = {"idx": 0, "image_input": views, "text_input": self.task_text,
                  "global_view_index": None,
                  "supervised_slot_indices": list(range(len(views)))}
        batch = self.collator([sample])
        self.brain.set_num_views(batch["num_views"])
        self._captured.clear()
        self.brain(
            input_ids=batch["input_ids"].to(self.device),
            attention_mask=batch["attention_mask"].to(self.device),
            pixel_values={key: v.to(self.device) for key, v in batch["pixel_values"].items()},
            latent_mask=batch["latent_mask"].to(self.device),
        )
        positions = batch["latent_positions"].to(self.device)
        return np.stack([
            gather_latents(self._captured[idx], positions, self.num_images, self.k)[0]
            .to(torch.float32).cpu().numpy()
            for idx in self.layers
        ], axis=0)
