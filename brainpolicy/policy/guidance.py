"""Guidance adapters: how the Brain's latents reach the Action Expert.

The U-Net's own conditioning is FiLM with one vector shared by every temporal
position of the action chunk. A guidance adapter instead lets the U-Net hidden
state (queries, one per chunk position) cross-attend to the Brain's latent
tokens (keys/values) and adds the result back as a residual:

    h <- h + out_proj( attn( q_proj(LN(h)), k/v_proj(kv_proj(LN(g))) ) )

One independent adapter sits after each of the 12 main-path residual blocks
(down 6, mid 2, up 4). Every adapter reads the same 16 guidance tokens: the
Brain blocks 8/13/18/23 x 4 latent tokens of this arm's view slot,
concatenated on the token axis without any layer embedding.

``out_proj`` is zero-initialized, so a freshly built adapter set leaves the
Action Expert's output unchanged. The adapters are attached as forward hooks
and stored outside the Action Expert's state dict; their weights are saved in
their own checkpoint field (``gadapt`` / ``gadapt_ema``).

Guidance is set once per policy query, before the denoising loop, so all
DDPM steps see the same guidance.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

ROUTING_MODE = "all_layers_all_blocks"

# Every ConditionalResidualBlock1D on the U-Net's main path, in execution order.
SITES = (
    ("down0_res0", ("down_modules", 0, 0)),
    ("down0_res1", ("down_modules", 0, 1)),
    ("down1_res0", ("down_modules", 1, 0)),
    ("down1_res1", ("down_modules", 1, 1)),
    ("down2_res0", ("down_modules", 2, 0)),
    ("down2_res1", ("down_modules", 2, 1)),
    ("mid0", ("mid_modules", 0)),
    ("mid1", ("mid_modules", 1)),
    ("up0_res0", ("up_modules", 0, 0)),
    ("up0_res1", ("up_modules", 0, 1)),
    ("up1_res0", ("up_modules", 1, 0)),
    ("up1_res1", ("up_modules", 1, 1)),
)


def _resolve(unet: nn.Module, path: Sequence) -> nn.Module:
    node = getattr(unet, path[0])
    for index in path[1:]:
        node = node[index]
    return node


class CrossAttentionAdapter(nn.Module):
    """``forward(x [B, C, T'], g [B, n, guidance_dim]) -> dx [B, C, T']``."""

    def __init__(self, hidden_dim: int, guidance_dim: int, width: int = 128, num_heads: int = 4):
        super().__init__()
        if width % num_heads != 0:
            raise ValueError("width must be divisible by num_heads")
        self.hidden_dim = int(hidden_dim)
        self.guidance_dim = int(guidance_dim)
        self.width = int(width)
        self.num_heads = int(num_heads)
        self.head_dim = self.width // self.num_heads
        # Per-token LayerNorm on the guidance: the Brain's hidden-state norms
        # shrink ~6x from block 8 to block 23.
        self.g_norm = nn.LayerNorm(self.guidance_dim)
        self.kv_proj = nn.Linear(self.guidance_dim, self.width)
        self.k_proj = nn.Linear(self.width, self.width)
        self.v_proj = nn.Linear(self.width, self.width)
        self.x_norm = nn.LayerNorm(self.hidden_dim)
        self.q_proj = nn.Linear(self.hidden_dim, self.width)
        self.out_proj = nn.Linear(self.width, self.hidden_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def _heads(self, t: torch.Tensor) -> torch.Tensor:
        b, n, _ = t.shape
        return t.reshape(b, n, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        if x.shape[1] != self.hidden_dim or g.shape[-1] != self.guidance_dim or g.shape[0] != x.shape[0]:
            raise ValueError(f"shape mismatch: x {tuple(x.shape)}, g {tuple(g.shape)}")
        xt = x.transpose(1, 2)                                   # [B, T', C]
        q = self._heads(self.q_proj(self.x_norm(xt)))
        kv = self.kv_proj(self.g_norm(g.to(xt.dtype)))
        k = self._heads(self.k_proj(kv))
        v = self._heads(self.v_proj(kv))
        attended = F.scaled_dot_product_attention(q, k, v)       # [B, H, T', hd]
        attended = attended.transpose(1, 2).reshape(xt.shape[0], xt.shape[1], self.width)
        return self.out_proj(attended).transpose(1, 2)          # [B, C, T']


class GuidanceAdapters(nn.Module):
    """The 12 site adapters of one Action Expert plus the current guidance."""

    def __init__(self, hidden_dims: Dict[str, int], cache_layers: Sequence[int],
                 guidance_dim: int = 896, width: int = 128, num_heads: int = 4):
        super().__init__()
        self.site_names = [name for name, _ in SITES]
        missing = [n for n in self.site_names if n not in hidden_dims]
        if missing:
            raise ValueError(f"missing hidden dims for sites {missing}")
        self.cache_layers = [int(l) for l in cache_layers]
        self.guidance_dim = int(guidance_dim)
        self.width = int(width)
        self.num_heads = int(num_heads)
        self.adapters = nn.ModuleList([
            CrossAttentionAdapter(hidden_dims[name], guidance_dim, width, num_heads)
            for name in self.site_names
        ])
        self._guidance: Optional[torch.Tensor] = None

    def set_guidance(self, layer_stack: torch.Tensor) -> None:
        """``[B, L, k, D]`` (or ``[B, T, L, k, D]``, last step used) for one policy query."""
        if layer_stack.dim() == 5:
            layer_stack = layer_stack[:, -1]
        if layer_stack.dim() != 4 or layer_stack.shape[1] != len(self.cache_layers) \
                or layer_stack.shape[-1] != self.guidance_dim:
            raise ValueError(
                f"guidance must be [B, {len(self.cache_layers)}, k, {self.guidance_dim}], "
                f"got {tuple(layer_stack.shape)}"
            )
        self._guidance = layer_stack

    def tokens(self) -> torch.Tensor:
        """``[B, L, k, D]`` -> ``[B, L*k, D]``."""
        if self._guidance is None:
            raise RuntimeError("set_guidance() must be called before the denoising loop")
        b, n_layers, k, dim = self._guidance.shape
        return self._guidance.reshape(b, n_layers * k, dim)

    def config(self) -> Dict:
        return {
            "routing_mode": ROUTING_MODE,
            "width": self.width,
            "heads": self.num_heads,
            "guidance_dim": self.guidance_dim,
            "layer_map": {},
            "sites": list(self.site_names),
            "cache_layers": list(self.cache_layers),
            "hidden_dims": {n: a.hidden_dim for n, a in zip(self.site_names, self.adapters)},
        }

    @classmethod
    def from_config(cls, config: Dict) -> "GuidanceAdapters":
        if config.get("routing_mode") != ROUTING_MODE or config.get("layer_pool", "none") != "none":
            raise ValueError(f"unsupported adapter config: {config.get('routing_mode')!r}")
        if list(config["sites"]) != [n for n, _ in SITES]:
            raise ValueError(f"unexpected adapter sites {config['sites']}")
        return cls(hidden_dims={k: int(v) for k, v in config["hidden_dims"].items()},
                   cache_layers=config["cache_layers"], guidance_dim=int(config["guidance_dim"]),
                   width=int(config["width"]), num_heads=int(config["heads"]))


def build_guidance_adapters(policy: nn.Module, cache_layers: Sequence[int],
                            guidance_dim: int = 896, width: int = 128,
                            num_heads: int = 4) -> GuidanceAdapters:
    """Size one adapter per site from the policy's actual U-Net."""
    hidden_dims = {name: int(_resolve(policy.model, path).out_channels) for name, path in SITES}
    return GuidanceAdapters(hidden_dims, cache_layers, guidance_dim, width, num_heads)


def attach(policy: nn.Module, adapters: GuidanceAdapters) -> List:
    """Register one forward hook per site. The adapters are stashed with
    ``object.__setattr__`` so they never enter ``policy.state_dict()``."""
    handles = []
    paths = dict(SITES)
    for index, name in enumerate(adapters.site_names):
        target = _resolve(policy.model, paths[name])
        handles.append(target.register_forward_hook(_make_hook(adapters, index)))
    object.__setattr__(policy, "_guidance_adapters", adapters)
    object.__setattr__(policy, "_guidance_handles", handles)
    return handles


def _make_hook(adapters: GuidanceAdapters, index: int):
    def hook(_module, _inputs, output):
        return output + adapters.adapters[index](output, adapters.tokens())
    return hook


def detach(policy: nn.Module) -> None:
    for handle in getattr(policy, "_guidance_handles", []) or []:
        handle.remove()
    object.__setattr__(policy, "_guidance_handles", [])
    object.__setattr__(policy, "_guidance_adapters", None)
