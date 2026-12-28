"""Geometry decoder used only by the Brain's training-time alignment loss.

The Brain produces ``m`` latent tokens per view (``m = len(align_layers) * k``
when several LM blocks are concatenated on the token axis). The 3D teacher
produces ``T`` feature tokens of width ``D`` per view (VGGT: ``T = 261``,
``D = 2048``). The decoder pads the ``m`` latents with ``T - m`` learned query
tokens, mixes them with a small pre-norm Transformer encoder at the LM width,
and projects to ``D``. The prediction is compared to the teacher's features of
the future frame; at deployment the decoder is discarded.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class GeometryDecoder(nn.Module):
    def __init__(self, num_latents: int, num_target_tokens: int, width: int,
                 target_dim: int, depth: int = 2, heads: int = 8):
        super().__init__()
        if num_target_tokens <= num_latents:
            raise ValueError(
                f"num_target_tokens ({num_target_tokens}) must exceed num_latents ({num_latents})"
            )
        self.num_latents = int(num_latents)
        self.num_target_tokens = int(num_target_tokens)
        self.width = int(width)
        self.target_dim = int(target_dim)

        # Learned queries for the target positions not covered by a latent.
        self.learnable_tokens = nn.Parameter(
            torch.randn(self.num_target_tokens - self.num_latents, self.width) * 0.02
        )
        block = nn.TransformerEncoderLayer(
            d_model=self.width, nhead=heads, dim_feedforward=2 * self.width,
            batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(block, num_layers=depth)
        self.out_proj = nn.Linear(self.width, self.target_dim) if self.target_dim != self.width else None

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """``[N, num_latents, width]`` -> ``[N, num_target_tokens, target_dim]``."""
        if latents.shape[-2:] != (self.num_latents, self.width):
            raise ValueError(
                f"expected [*, {self.num_latents}, {self.width}] latents, got {tuple(latents.shape)}"
            )
        queries = self.learnable_tokens.to(latents.dtype).unsqueeze(0).expand(latents.shape[0], -1, -1)
        tokens = self.transformer(torch.cat([latents, queries], dim=1))
        return tokens if self.out_proj is None else self.out_proj(tokens)


class AlignmentHead(nn.Module):
    """Token-axis concatenation of several LM blocks' latents -> one decoder.

    The fusion itself has no parameters: ``L`` blocks x ``k`` tokens become
    ``L * k`` tokens of the LM width, and the decoder has no positional
    encoding, so it sees them as one unordered set.
    """

    def __init__(self, num_layers: int, k: int, width: int, num_target_tokens: int,
                 target_dim: int, depth: int = 2, heads: int = 8):
        super().__init__()
        self.decoder = GeometryDecoder(num_layers * k, num_target_tokens, width,
                                       target_dim, depth=depth, heads=heads)

    def forward(self, layer_latents) -> torch.Tensor:
        """``layer_latents``: list of ``[N, k, width]`` (one per block) -> decoded."""
        return self.decoder(torch.cat(list(layer_latents), dim=-2))
