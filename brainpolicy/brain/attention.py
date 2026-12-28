"""Bidirectional attention inside the latent-token block.

The Brain emits ``num_images * k`` latent tokens as one contiguous span. Under a
plain causal mask a latent token only sees the latents before it; here exactly
the latent x latent sub-block is made bidirectional:

    allowed[b, q, kv] = (kv <= q  OR  (is_latent[b, q] AND is_latent[b, kv]))
                        AND attention_mask_2d[b, kv]

Every other entry is identical to the causal mask. The mask is built with
``transformers.masking_utils.create_causal_mask(or_mask_function=...)``
(transformers >= 4.55, torch >= 2.6) and is a dense boolean mask for the SDPA
attention backend.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
from transformers.masking_utils import create_causal_mask


def latent_mask_from_ids(input_ids: torch.Tensor, latent_token_id: int,
                         attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """``[B, S]`` bool: True at every non-padding latent placeholder."""
    is_latent = input_ids == int(latent_token_id)
    if attention_mask is not None:
        is_latent = is_latent & attention_mask.to(dtype=torch.bool, device=is_latent.device)
    return is_latent


def splice_prefix(flags: torch.Tensor, prefix_len: int) -> torch.Tensor:
    """Insert ``prefix_len`` zero columns after position 0.

    Mirrors the Brain's ``[BOS] ++ patches ++ text[1:]`` embedding splice, so a
    flag computed on ``input_ids`` lines up with the sequence the LM sees.
    """
    if prefix_len <= 0:
        return flags
    pad = flags.new_zeros((flags.shape[0], prefix_len))
    return torch.cat([flags[:, :1], pad, flags[:, 1:]], dim=1)


def _latent_pair_overlay(is_latent: torch.Tensor) -> Callable:
    def inner_mask(batch_idx, head_idx, q_idx, kv_idx):
        return is_latent[batch_idx, q_idx] & is_latent[batch_idx, kv_idx]
    return inner_mask


def build_latent_attention_mask(config, inputs_embeds: torch.Tensor,
                                attention_mask_2d: torch.Tensor,
                                cache_position: torch.Tensor,
                                is_latent: Optional[torch.Tensor]):
    """The ``attention_mask`` to hand to the LM (prefill only, no KV cache)."""
    if is_latent is None:
        return attention_mask_2d
    expected = (inputs_embeds.shape[0], inputs_embeds.shape[1])
    if tuple(is_latent.shape) != expected:
        raise ValueError(
            f"is_latent must be [B, S] = {expected}, got {tuple(is_latent.shape)}; "
            "run it through splice_prefix() first"
        )
    return create_causal_mask(
        config=config,
        input_embeds=inputs_embeds,
        attention_mask=attention_mask_2d,
        cache_position=cache_position,
        past_key_values=None,
        position_ids=None,
        or_mask_function=_latent_pair_overlay(is_latent.to(inputs_embeds.device)),
    )


def reference_mask(is_latent: torch.Tensor,
                   attention_mask_2d: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Dense ``[B, 1, S, S]`` bool mask written straight from the spec (for tests)."""
    batch, seq_len = is_latent.shape
    pos = torch.arange(seq_len, device=is_latent.device)
    causal = (pos.unsqueeze(1) >= pos.unsqueeze(0)).unsqueeze(0).expand(batch, seq_len, seq_len)
    allowed = causal | (is_latent.unsqueeze(2) & is_latent.unsqueeze(1))
    if attention_mask_2d is not None:
        allowed = allowed & attention_mask_2d.to(torch.bool).unsqueeze(1)
    return allowed.unsqueeze(1)
