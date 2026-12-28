"""The Action Expert: a conditional-UNet diffusion policy for one arm.

Conditioning (FiLM ``global_cond``) is local only -- the arm's own camera at
``cond_obs_steps`` recent frames, its proprioception, and a frozen embedding
of the task instruction::

    global_cond = [img(t-1) | img(t) | lang | qpos(t-1) | qpos(t)]
                = 2*128 + 128 + 2*9 = 402

The Brain does not enter ``global_cond`` at all. It reaches the U-Net only
through the guidance adapters (``guidance.py``), which are attached as forward
hooks and live outside this module's state dict.

Built on the Diffusion Policy components shipped with RoboFactory
(``ConditionalUnet1D``, ResNet-18 ``MultiImageObsEncoder``, DDPM).
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from einops import reduce

from brainpolicy import third_party  # noqa: F401  (puts diffusion_policy on sys.path)
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from diffusion_policy.model.diffusion.mask_generator import LowdimMaskGenerator
from diffusion_policy.model.vision.model_getter import get_resnet
from diffusion_policy.model.vision.multi_image_obs_encoder import MultiImageObsEncoder


class ActionExpert(nn.Module):
    def __init__(self, image_shape=(3, 240, 320), state_dim: int = 9, action_dim: int = 8,
                 horizon: int = 16, n_obs_steps: int = 3, n_action_steps: int = 8,
                 cond_slot_dim: int = 128, cond_obs_steps: int = 2, lang_dim: int = 1152,
                 num_train_timesteps: int = 100, num_inference_steps: int = 100):
        super().__init__()
        if horizon < n_obs_steps - 1 + n_action_steps:
            raise ValueError("horizon must cover n_obs_steps - 1 + n_action_steps")
        if not 1 <= cond_obs_steps <= n_obs_steps:
            raise ValueError("cond_obs_steps must be in [1, n_obs_steps]")
        self.horizon = horizon
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.action_dim = action_dim
        self.state_dim = state_dim
        self.cond_obs_steps = cond_obs_steps
        self.lang_dim = int(lang_dim)

        # Construction order fixes the parameter-initialization RNG stream.
        self.obs_encoder = MultiImageObsEncoder(
            shape_meta={"obs": {"head_cam": {"shape": image_shape, "type": "rgb"}}},
            rgb_model=get_resnet("resnet18", weights=None),
            resize_shape=None, crop_shape=None, random_crop=True,
            use_group_norm=True, share_rgb_model=False, imagenet_norm=True,
        )
        self.image_feature_dim = self.obs_encoder.output_shape()[0]
        self.cond_slot_dim = cond_slot_dim
        self.img_down = nn.Linear(self.image_feature_dim, cond_slot_dim)
        # Frozen instruction embedding: a persistent buffer (never a parameter),
        # projected by a trainable linear layer into one conditioning slot.
        self.lang_proj = nn.Linear(self.lang_dim, cond_slot_dim)
        self.register_buffer("lang_embed", torch.zeros(self.lang_dim), persistent=True)

        self.global_cond_dim = (cond_obs_steps + 1) * cond_slot_dim + cond_obs_steps * state_dim
        self.model = ConditionalUnet1D(
            input_dim=action_dim, local_cond_dim=None, global_cond_dim=self.global_cond_dim,
            diffusion_step_embed_dim=128, down_dims=(256, 512, 1024), kernel_size=5,
            n_groups=8, cond_predict_scale=True,
        )
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=num_train_timesteps, beta_start=0.0001, beta_end=0.02,
            beta_schedule="squaredcos_cap_v2", variance_type="fixed_small",
            clip_sample=True, prediction_type="epsilon",
        )
        self.mask_generator = LowdimMaskGenerator(
            action_dim=action_dim, obs_dim=0, max_n_obs_steps=n_obs_steps,
            fix_obs_steps=True, action_visible=False,
        )
        self.num_inference_steps = num_inference_steps
        self.normalizer = LinearNormalizer()
        for name, param in self.named_parameters():
            if name == "_dummy_variable" or name.endswith("._dummy_variable"):
                param.requires_grad_(False)

    # -- per-arm state -----------------------------------------------------

    def set_normalizer(self, normalizer: LinearNormalizer) -> None:
        self.normalizer.load_state_dict(normalizer.state_dict())

    def set_language_embedding(self, embedding: torch.Tensor) -> None:
        embedding = torch.as_tensor(embedding).detach().reshape(-1).float()
        if embedding.shape[0] != self.lang_dim:
            raise ValueError(f"language embedding has width {embedding.shape[0]}, expected {self.lang_dim}")
        with torch.no_grad():
            self.lang_embed.copy_(embedding.to(self.lang_embed.device))

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    # -- conditioning ------------------------------------------------------

    def _language_slot(self, batch_size: int, dtype, device,
                       embedding: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``[B, 1, slot]``: the buffer's single instruction, or a per-sample
        ``[B, lang_dim]`` embedding (used when pretraining across several tasks)."""
        if embedding is None:
            slot = self.lang_proj(self.lang_embed.to(device=device, dtype=dtype))
            return slot.unsqueeze(0).expand(batch_size, -1).unsqueeze(1)
        embedding = embedding.to(device=device, dtype=dtype)
        if embedding.shape != (batch_size, self.lang_dim):
            raise ValueError(f"per-sample lang_embed must be [{batch_size}, {self.lang_dim}]")
        return self.lang_proj(embedding).unsqueeze(1)

    def global_conditioning(self, nobs: Dict[str, torch.Tensor]) -> torch.Tensor:
        batch_size = nobs["agent_pos"].shape[0]
        T = self.n_obs_steps
        head_cam = nobs["head_cam"][:, :T]
        flat = head_cam.reshape(batch_size * T, *head_cam.shape[2:])
        img_feat = self.img_down(self.obs_encoder({"head_cam": flat})).reshape(
            batch_size, T, self.cond_slot_dim
        )
        stream = img_feat[:, -self.cond_obs_steps:]
        stream = torch.cat([
            stream,
            self._language_slot(batch_size, stream.dtype, stream.device,
                                embedding=nobs.get("lang_embed")),
        ], dim=1)
        state = nobs["agent_pos"][:, -self.cond_obs_steps:].reshape(batch_size, -1)
        return torch.cat([stream.reshape(batch_size, -1), state], dim=-1)

    def _normalize_obs(self, obs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        nobs = self.normalizer.normalize({"head_cam": obs["head_cam"], "agent_pos": obs["agent_pos"]})
        if "lang_embed" in obs:
            nobs["lang_embed"] = obs["lang_embed"]
        return nobs

    # -- training ----------------------------------------------------------

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Epsilon-prediction MSE at a random DDPM timestep."""
        nobs = self._normalize_obs(batch["obs"])
        trajectory = self.normalizer["action"].normalize(batch["action"])
        batch_size = trajectory.shape[0]
        condition_mask = self.mask_generator(trajectory.shape).to(device=trajectory.device)
        noise = torch.randn(trajectory.shape, device=trajectory.device, dtype=trajectory.dtype)
        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps,
                                  (batch_size,), device=trajectory.device).long()
        noisy = self.noise_scheduler.add_noise(trajectory, noise, timesteps)
        noisy[condition_mask] = trajectory[condition_mask]
        pred = self.model(noisy, timesteps, local_cond=None,
                          global_cond=self.global_conditioning(nobs))
        loss = F.mse_loss(pred, noise, reduction="none")
        loss = loss * (~condition_mask).to(loss.dtype)
        return reduce(loss, "b ... -> b (...)", "mean").mean()

    def forward(self, batch):
        return self.compute_loss(batch)

    # -- inference ---------------------------------------------------------

    def conditional_sample(self, condition_data, condition_mask, global_cond, generator=None):
        condition_mask = condition_mask.to(device=condition_data.device)
        trajectory = torch.randn(size=condition_data.shape, dtype=condition_data.dtype,
                                 device=condition_data.device, generator=generator)
        scheduler = self.noise_scheduler
        scheduler.set_timesteps(self.num_inference_steps)
        for t in scheduler.timesteps:
            trajectory[condition_mask] = condition_data[condition_mask]
            model_output = self.model(trajectory, t, local_cond=None, global_cond=global_cond)
            trajectory = scheduler.step(model_output, t, trajectory, generator=generator).prev_sample
        trajectory[condition_mask] = condition_data[condition_mask]
        return trajectory

    @torch.no_grad()
    def predict_action(self, obs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Returns ``action`` (the executed slice, ``action_pred[n_obs-1 : n_obs-1+n_action]``)
        and the full ``action_pred`` chunk."""
        nobs = self._normalize_obs(obs)
        global_cond = self.global_conditioning(nobs)
        batch_size = nobs["agent_pos"].shape[0]
        cond_data = torch.zeros((batch_size, self.horizon, self.action_dim),
                                device=self.device, dtype=self.dtype)
        cond_mask = self.mask_generator(cond_data.shape).to(device=cond_data.device)
        sample = self.conditional_sample(cond_data, cond_mask, global_cond)
        action_pred = self.normalizer["action"].unnormalize(sample[..., : self.action_dim])
        start = self.n_obs_steps - 1
        return {"action": action_pred[:, start:start + self.n_action_steps], "action_pred": action_pred}
