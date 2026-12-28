"""The 3D Brain: DINOv2 + SigLIP vision towers -> MLP projector -> Qwen2.5-0.5B.

The backbone is the public Prismatic VLM checkpoint
``Stanford-ILIAD/prism-qwen25-extra-dinosiglip-224px-0_5b``. Its input
sequence is

    [BOS] ++ [n_views * 256 projected patch embeddings] ++ [text tokens]

and the language model has hidden size 896 and 24 decoder blocks. The text
part ends with a block of ``num_images * k`` latent placeholder tokens whose
hidden states are the Brain's output (see ``collate.py``).

Only the projector and LM are loaded from the checkpoint; the two vision
towers come from timm with explicitly pinned pretrained tags. Module and
parameter names match the upstream checkpoint (``projector.0/2/4``,
``llm.model.*``) so it loads without remapping.

The n views are encoded independently and their patch tokens are concatenated
with no view-identity embedding; cross-view fusion happens inside the LM.
"""

from __future__ import annotations

import os
from functools import partial
from typing import Dict, Optional

import torch
import torch.nn as nn

# Pretrained tags are pinned explicitly. timm 1.0.x made `.v2_webli` (SigLIP 2)
# the default tag for `vit_so400m_patch14_siglip_224`, while the Prismatic
# projector was fitted to SigLIP v1 (`.webli`). The checkpoint carries no
# vision weights, so a changed default would silently swap the encoder;
# `_assert_pinned_tag` turns that into a loud failure.
DINO_TIMM_ID = "vit_large_patch14_reg4_dinov2.lvd142m"
SIGLIP_TIMM_ID = "vit_so400m_patch14_siglip_224.webli"
LLM_HF_ID = "Qwen/Qwen2.5-0.5B"
NUM_EXTRA_TOKENS = 256          # the "extra" in qwen25-0_5b-extra
EMBED_PAD_MULTIPLE = 64
DEFAULT_IMAGE_SIZE = 224

# The latent token and the two markers around the latent block reuse
# pretrained extra-token rows (<|extra_0|>, <|extra_1|>, <|extra_2|>) instead of
# growing the vocabulary, so their embeddings are trained and their ids are
# deterministic.
LATENT_TOKEN_NAMES = ("latent", "start", "end")
LATENT_EXTRA_SLOTS = (0, 1, 2)


def _unpack(value):
    """timm's get_intermediate_layers returns a 1-element tuple (0.9.x) or list (1.0.x)."""
    return value[0] if isinstance(value, (tuple, list)) else value


def _assert_pinned_tag(timm_id: str) -> None:
    import timm
    from timm.models import get_pretrained_cfg

    if "." not in timm_id:
        raise ValueError(f"{timm_id!r} has no explicit pretrained tag")
    if timm_id not in timm.list_pretrained(timm_id.split(".")[0] + "*"):
        raise RuntimeError(
            f"pretrained tag {timm_id!r} is not available in timm {timm.__version__}"
        )
    cfg = get_pretrained_cfg(timm_id)
    if cfg.hf_hub_id != f"timm/{timm_id}":
        raise RuntimeError(
            f"{timm_id!r} resolves to hub id {cfg.hf_hub_id!r}, expected 'timm/{timm_id}'"
        )


class DinoSigLIPTowers(nn.Module):
    """Frozen DINOv2 ViT-L/14-reg4 + SigLIP SO400M/14, fused on the channel axis.

    Both towers are read at their second-to-last block and return patch tokens
    only (CLS and register tokens stripped): ``1024 + 1152 = 2176`` channels.
    ``num_views`` may change between batches (``set_num_views``).
    """

    def __init__(self, image_size: int = DEFAULT_IMAGE_SIZE, num_views: int = 1,
                 pretrained: bool = True):
        super().__init__()
        import timm

        self.image_size = image_size
        self.num_views = int(num_views)
        if pretrained:
            _assert_pinned_tag(DINO_TIMM_ID)
            _assert_pinned_tag(SIGLIP_TIMM_ID)

        self.dino = timm.create_model(
            DINO_TIMM_ID, pretrained=pretrained, num_classes=0, img_size=image_size
        ).eval()
        self.siglip = timm.create_model(
            SIGLIP_TIMM_ID, pretrained=pretrained, num_classes=0, img_size=image_size
        ).eval()
        self._dino_forward = partial(
            self.dino.get_intermediate_layers, n={len(self.dino.blocks) - 2}
        )
        self._siglip_forward = partial(
            self.siglip.get_intermediate_layers, n={len(self.siglip.blocks) - 2}
        )
        if self.dino.patch_embed.num_patches != self.siglip.patch_embed.num_patches:
            raise ValueError("DINOv2 and SigLIP patch counts differ")
        self.requires_grad_(False)

    @property
    def embed_dim(self) -> int:
        return self.dino.embed_dim + self.siglip.embed_dim

    @property
    def patches_per_view(self) -> int:
        return self.dino.patch_embed.num_patches

    @property
    def num_patches(self) -> int:
        return self.patches_per_view * self.num_views

    def set_num_views(self, num_views: int) -> None:
        if num_views < 1:
            raise ValueError(f"num_views must be >= 1, got {num_views}")
        self.num_views = int(num_views)

    def data_configs(self) -> Dict[str, dict]:
        import timm

        dino_cfg = timm.data.resolve_model_data_config(self.dino)
        siglip_cfg = timm.data.resolve_model_data_config(self.siglip)
        for cfg in (dino_cfg, siglip_cfg):
            cfg["input_size"] = (3, self.image_size, self.image_size)
        return {"dino": dino_cfg, "siglip": siglip_cfg}

    def train(self, mode: bool = True):
        super().train(mode)
        self.dino.eval()
        self.siglip.eval()
        return self

    def forward(self, pixel_values: Dict[str, torch.Tensor]) -> torch.Tensor:
        """``{"dino"|"siglip": [B, T, 3, H, W]}`` -> ``[B, num_views * P, 2176]``."""
        patches = []
        for key, runner in (("dino", self._dino_forward), ("siglip", self._siglip_forward)):
            value = pixel_values[key]
            if value.ndim != 5:
                raise ValueError(f"pixel_values['{key}'] must be [B, T, C, H, W]")
            if value.shape[1] < self.num_views:
                raise ValueError(
                    f"pixel_values['{key}'] has {value.shape[1]} views but "
                    f"num_views={self.num_views}"
                )
            batch, _, channels, height, width = value.shape
            flat = value[:, : self.num_views].reshape(
                batch * self.num_views, channels, height, width
            )
            out = _unpack(runner(flat))
            patches.append(out.reshape(batch, self.num_views * out.shape[1], out.shape[2]))
        return torch.cat(patches, dim=2)


class FusedMLPProjector(nn.Module):
    """Vision -> LM projector; parameter names match the Prismatic checkpoint."""

    def __init__(self, fused_vision_dim: int, llm_dim: int):
        super().__init__()
        self.initial_projection_dim = fused_vision_dim * 4
        self.projector = nn.Sequential(
            nn.Linear(fused_vision_dim, self.initial_projection_dim, bias=True),
            nn.GELU(),
            nn.Linear(self.initial_projection_dim, llm_dim, bias=True),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim, bias=True),
        )

    def forward(self, fused_img_patches: torch.Tensor) -> torch.Tensor:
        return self.projector(fused_img_patches)


class Brain(nn.Module):
    """Frozen vision towers + trainable projector + Qwen2.5-0.5B."""

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        llm_id: str = LLM_HF_ID,
        image_size: int = DEFAULT_IMAGE_SIZE,
        num_views: int = 1,
        attn_implementation: str = "sdpa",
        torch_dtype: torch.dtype = torch.bfloat16,
        pretrained_towers: bool = True,
        cache_dir: Optional[str] = None,
    ):
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.vision = DinoSigLIPTowers(
            image_size=image_size, num_views=num_views, pretrained=pretrained_towers
        )
        self.tokenizer = AutoTokenizer.from_pretrained(llm_id, cache_dir=cache_dir)
        added = self.tokenizer.add_tokens([f"<|extra_{i}|>" for i in range(NUM_EXTRA_TOKENS)])
        if added != NUM_EXTRA_TOKENS:
            raise RuntimeError(f"expected to add {NUM_EXTRA_TOKENS} extra tokens, added {added}")

        self.llm = AutoModelForCausalLM.from_pretrained(
            llm_id, attn_implementation=attn_implementation,
            torch_dtype=torch_dtype, cache_dir=cache_dir,
        )
        self.llm.config.pad_token_id = self.tokenizer.pad_token_id
        self.llm.resize_token_embeddings(len(self.tokenizer), pad_to_multiple_of=EMBED_PAD_MULTIPLE)

        self.projector = FusedMLPProjector(self.vision.embed_dim, self.hidden_size)
        self.projector.to(torch_dtype)

        self.latent_token_ids = {
            name: self._extra_token_id(slot)
            for name, slot in zip(LATENT_TOKEN_NAMES, LATENT_EXTRA_SLOTS)
        }
        self.latent_token_id = self.latent_token_ids["latent"]

        if checkpoint_path is not None:
            self.load_checkpoint(checkpoint_path)

    # -- introspection -----------------------------------------------------

    @property
    def hidden_size(self) -> int:
        return int(self.llm.config.hidden_size)

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def layers(self) -> nn.ModuleList:
        """Decoder blocks. A forward hook on ``layers[i]`` captures block ``i``'s
        output, i.e. ``output_hidden_states[i + 1]``."""
        return self.llm.model.layers

    def set_num_views(self, num_views: int) -> None:
        self.vision.set_num_views(num_views)

    def _extra_token_id(self, slot: int) -> int:
        token = f"<|extra_{slot}|>"
        token_id = self.tokenizer.convert_tokens_to_ids(token)
        if token_id is None or token_id == self.tokenizer.unk_token_id:
            raise RuntimeError(f"{token} is not in the tokenizer")
        return int(token_id)

    # -- checkpoint --------------------------------------------------------

    def load_checkpoint(self, path: str, strict: bool = True) -> Dict[str, list]:
        """Load ``{"model": {"projector": ..., "llm_backbone": ...}}`` weights.

        Accepts both the upstream Prismatic checkpoint and a Brain checkpoint
        written by ``save``. Returns ``{group: [missing, unexpected]}``.
        """
        if not os.path.isfile(path):
            raise FileNotFoundError(f"brain checkpoint not found: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        state = payload.get("model", payload)

        report = {}
        if "projector" in state:
            missing, unexpected = self.projector.load_state_dict(state["projector"], strict=strict)
            report["projector"] = [list(missing), list(unexpected)]
        if "llm_backbone" in state:
            llm_state = state["llm_backbone"]
            if any(k.startswith("llm.") for k in llm_state):
                llm_state = {k[len("llm."):]: v for k, v in llm_state.items()
                             if k.startswith("llm.")}
            missing, unexpected = self.llm.load_state_dict(llm_state, strict=strict)
            report["llm"] = [list(missing), list(unexpected)]
        if "vision_backbone" in state:
            remapped = {
                key.replace("dino_featurizer.", "dino.").replace("siglip_featurizer.", "siglip."): value
                for key, value in state["vision_backbone"].items()
            }
            missing, unexpected = self.vision.load_state_dict(remapped, strict=False)
            report["vision"] = [list(missing), list(unexpected)]
        return report

    def save(self, path: str, extra: Optional[dict] = None) -> None:
        payload = {
            "model": {
                "projector": self.projector.state_dict(),
                "llm_backbone": {f"llm.{k}": v for k, v in self.llm.state_dict().items()},
            },
            "brain_config": {
                "llm_id": LLM_HF_ID,
                "hidden_size": self.hidden_size,
                "num_layers": self.num_layers,
                "image_size": self.vision.image_size,
                "patches_per_view": self.vision.patches_per_view,
                "vision_embed_dim": self.vision.embed_dim,
                "latent_token_ids": self.latent_token_ids,
            },
        }
        if extra:
            payload.update(extra)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = f"{path}.tmp.{os.getpid()}"
        torch.save(payload, tmp)
        os.replace(tmp, path)

    # -- freezing ----------------------------------------------------------

    def freeze_for_alignment(self, deepest_supervised_layer: int) -> Dict[str, int]:
        """Freeze everything the alignment loss cannot reach.

        Towers, decoder blocks after the deepest supervised block, the final
        norm and ``lm_head`` (tied to the input embeddings in Qwen2.5-0.5B, so
        the embedding table is frozen too).
        """
        self.vision.requires_grad_(False)
        layers = self.layers
        idx = deepest_supervised_layer
        if idx < 0:
            idx += len(layers)
        if not 0 <= idx < len(layers):
            raise ValueError(f"layer {deepest_supervised_layer} out of range")
        for layer in layers[idx + 1:]:
            layer.requires_grad_(False)
        if hasattr(self.llm.model, "norm"):
            self.llm.model.norm.requires_grad_(False)
        if hasattr(self.llm, "lm_head"):
            self.llm.lm_head.requires_grad_(False)
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return {"deepest_layer": idx, "trainable": trainable,
                "frozen": total - trainable, "total": total}

    # -- forward -----------------------------------------------------------

    def embed_multimodal(self, input_ids, attention_mask, pixel_values):
        """Build ``[BOS | n*P patches | text]`` embeddings and the matching mask.

        A text token at ``input_ids`` index ``p >= 1`` lands at sequence index
        ``p + n*P``.
        """
        with torch.no_grad():
            patch_features = self.vision(pixel_values)
        patch_embeds = self.projector(
            patch_features.to(self.projector.projector[0].weight.dtype)
        )
        text_embeds = self.llm.get_input_embeddings()(input_ids)
        patch_embeds = patch_embeds.to(text_embeds.dtype)
        embeds = torch.cat([text_embeds[:, :1, :], patch_embeds, text_embeds[:, 1:, :]], dim=1)
        patch_mask = attention_mask.new_ones((attention_mask.shape[0], patch_embeds.shape[1]))
        mask = torch.cat([attention_mask[:, :1], patch_mask, attention_mask[:, 1:]], dim=1)
        return embeds, mask

    def forward(self, input_ids, attention_mask, pixel_values, latent_mask=None,
                bidirectional_latents: bool = True):
        """Run the LM. Hidden states are read by the caller's forward hooks.

        ``latent_mask`` is ``[B, S]`` over the spliced sequence. With
        ``bidirectional_latents`` the latent tokens attend to each other in both
        directions; every other attention entry stays causal.
        """
        inputs_embeds, mask_2d = self.embed_multimodal(input_ids, attention_mask, pixel_values)
        cache_position = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
        attn_mask = mask_2d
        if bidirectional_latents:
            from .attention import build_latent_attention_mask

            attn_mask = build_latent_attention_mask(
                config=self.llm.config, inputs_embeds=inputs_embeds,
                attention_mask_2d=mask_2d, cache_position=cache_position,
                is_latent=latent_mask,
            )
        return self.llm.model(
            inputs_embeds=inputs_embeds, attention_mask=attn_mask,
            cache_position=cache_position, use_cache=False,
            output_hidden_states=False, return_dict=True,
        )
