"""Datasets, collation and action/state normalization for the Action Experts.

One dataset item is one (frame, arm): the arm's own camera at the last
``n_obs_steps`` frames, its joint positions at those frames, and the
``horizon``-step action chunk starting at ``t - n_obs_steps + 1``. Images and
proprioception come from the RoboFactory ``.h5`` files (or a decoded-image
cache, which yields byte-identical frames); Brain latents come from the
per-frame latent cache written by ``scripts/cache_latents.py``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Dict, List, Optional

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from brainpolicy import third_party  # noqa: F401
from diffusion_policy.common.normalize_util import get_image_range_normalizer
from diffusion_policy.model.common.normalizer import LinearNormalizer


def to_float_images(head_cam: torch.Tensor) -> torch.Tensor:
    """uint8 [0, 255] -> float32 [0, 1] (done on the GPU to keep IPC small)."""
    return head_cam.float().div_(255.0) if head_cam.dtype == torch.uint8 else head_cam


def move_to_device(obj, device):
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, Mapping):
        return {key: move_to_device(value, device) for key, value in obj.items()}
    return obj


def pad_or_trim(array, dim: int) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    if array.shape[-1] == dim:
        return array
    out = np.zeros(array.shape[:-1] + (dim,), dtype=np.float32)
    usable = min(dim, array.shape[-1])
    out[..., :usable] = array[..., :usable]
    return out


def _gather_rows(store, indices, offset: int = 0, count: Optional[int] = None) -> np.ndarray:
    """Read ``store[offset + indices]`` (duplicates allowed) with a bounds check."""
    indices = np.asarray(indices, dtype=np.int64)
    limit = store.shape[0] if count is None else count
    if indices.size and (indices.min() < 0 or indices.max() >= limit):
        raise IndexError(f"indices [{indices.min()}, {indices.max()}] out of bounds ({limit})")
    unique, inverse = np.unique(indices, return_inverse=True)
    return np.asarray(store[offset + unique])[inverse]


def _agent_key_order(key: str):
    prefix, sep, suffix = key.rpartition("-")
    return (prefix, int(suffix)) if sep and suffix.isdigit() else (key, -1)


def _arm_nodes(traj, agent_slot: int):
    """(actions, qpos) h5 datasets for one arm; single-robot files are flat."""
    action_node = traj["actions"]
    obs_agent = traj["obs"]["agent"]
    if isinstance(action_node, h5py.Dataset):
        return action_node, obs_agent["qpos"]
    keys = sorted(action_node.keys(), key=_agent_key_order)
    key = f"panda-{agent_slot}" if f"panda-{agent_slot}" in action_node else keys[min(agent_slot, len(keys) - 1)]
    return action_node[key], obs_agent[key]["qpos"]


class ArmDataset(Dataset):
    """Every (frame, supervised view) of a converted jsonl."""

    def __init__(self, jsonl_path: str, raw_root: str, state_dim: int = 9, action_dim: int = 8,
                 horizon: int = 16, n_obs_steps: int = 3, decoded_root: Optional[str] = None):
        self.raw_root = raw_root
        self.decoded_root = decoded_root or None
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.horizon = horizon
        self.n_obs_steps = n_obs_steps
        with open(jsonl_path, "r", encoding="utf-8") as handle:
            entries = [json.loads(line) for line in handle if line.strip()]
        self.items = []
        for entry in entries:
            supervised = entry.get("supervised_view_indices", list(range(len(entry["image_input"]))))
            slots = entry.get("supervised_slot_indices", list(range(len(supervised))))
            for local_i, raw_view_idx in enumerate(supervised):
                self.items.append({"entry": entry, "agent_slot": int(slots[local_i]),
                                   "raw_view_idx": int(raw_view_idx)})
        self._h5 = None
        self._decoded = None  # opened lazily per DataLoader worker

    def __len__(self):
        return len(self.items)

    def _h5_file(self, task: str):
        if self._h5 is None:
            self._h5 = {}
        if task not in self._h5:
            self._h5[task] = h5py.File(os.path.join(self.raw_root, task, f"{task}.h5"), "r")
        return self._h5[task]

    def _decoded_store(self, task: str, camera: str):
        if not self.decoded_root:
            return None
        if self._decoded is None:
            self._decoded = {}
        key = (task, camera)
        if key not in self._decoded:
            base = os.path.join(self.decoded_root, f"{task}__{camera}")
            with open(base + ".index.json", "r", encoding="utf-8") as handle:
                meta = json.load(handle)
            if meta.get("codec", "raw") != "raw":
                raise ValueError(f"{base}: only the raw decoded-image codec is supported")
            self._decoded[key] = (np.load(base + ".u8.npy", mmap_mode="r"), meta["index"])
        return self._decoded[key]

    def _load_arrays(self, entry, agent_slot: int, raw_view_idx: int):
        task = entry["task"]
        traj_key = f"traj_{entry['raw_episode_id']}"
        t = int(entry["timestep"])
        camera = entry["camera_names"][raw_view_idx]
        traj = self._h5_file(task)[traj_key]
        actions, qpos = _arm_nodes(traj, agent_slot)

        seq_start = t - self.n_obs_steps + 1
        obs_idx = [max(0, seq_start + i) for i in range(self.n_obs_steps)]
        act_idx = [min(actions.shape[0] - 1, max(0, seq_start + i)) for i in range(self.horizon)]
        decoded = self._decoded_store(task, camera)
        if decoded is None:
            head_cam = _gather_rows(traj["obs"]["sensor_data"][camera]["rgb"], obs_idx)
        else:
            store, index = decoded
            offset, count = index[traj_key]
            head_cam = _gather_rows(store, obs_idx, offset=offset, count=count)
        agent_pos = pad_or_trim(_gather_rows(qpos, obs_idx), self.state_dim)
        action = pad_or_trim(_gather_rows(actions, act_idx), self.action_dim)
        return np.ascontiguousarray(np.moveaxis(head_cam, -1, 1)), agent_pos, action

    def __getitem__(self, idx):
        item = self.items[idx]
        head_cam, agent_pos, action = self._load_arrays(item["entry"], item["agent_slot"], item["raw_view_idx"])
        return {"entry": item["entry"], "agent_slot": item["agent_slot"],
                "head_cam": head_cam, "agent_pos": agent_pos, "action": action}


class MultiTaskArmDataset(ArmDataset):
    """Stage A: several single-robot tasks pooled, with a per-sample instruction."""

    def __init__(self, *args, task_embeddings: Dict[str, np.ndarray], **kwargs):
        super().__init__(*args, **kwargs)
        self.task_embeddings = {t: np.ascontiguousarray(np.asarray(v, dtype=np.float32))
                                for t, v in task_embeddings.items()}
        missing = sorted({it["entry"]["task"] for it in self.items} - set(self.task_embeddings))
        if missing:
            raise KeyError(f"no cached instruction embedding for {missing}")

    def __getitem__(self, idx):
        sample = super().__getitem__(idx)
        sample["lang_embed"] = self.task_embeddings[sample["entry"]["task"]]
        return sample


def read_cache_meta(latent_root: str) -> dict:
    path = os.path.join(latent_root, "_meta.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} missing: build the cache with scripts/cache_latents.py")
    with open(path) as handle:
        return json.load(handle)


class TaskArmLatentDataset(ArmDataset):
    """Stage B/C: one (task, arm), plus that arm's slot of the Brain latent cache.

    The cache holds ``[L, num_images, k, D]`` per frame (all arms, all cached
    blocks); this arm reads ``[L, k, D]`` in the cache's layer order.
    """

    def __init__(self, jsonl_path, raw_root, latent_root, task, arm, state_dim=9, action_dim=8,
                 horizon=16, n_obs_steps=3, decoded_root=None):
        super().__init__(jsonl_path, raw_root, state_dim, action_dim, horizon, n_obs_steps,
                         decoded_root=decoded_root)
        self.items = [it for it in self.items
                      if it["entry"].get("task") == task and it["agent_slot"] == int(arm)]
        if not self.items:
            raise ValueError(f"no samples for task={task!r} arm={arm} in {jsonl_path}")
        self.task, self.arm, self.latent_root = task, int(arm), latent_root
        meta = read_cache_meta(latent_root)
        self.cache_layers = [int(l) for l in meta["extract_layers"]]
        self.expected_shape = (len(self.cache_layers), int(meta["num_images"]), int(meta["k"]),
                               int(meta["latent_dim"]))

    def __getitem__(self, idx):
        sample = super().__getitem__(idx)
        entry = sample["entry"]
        episode = entry.get("raw_episode_id", entry.get("episode_id"))
        path = os.path.join(self.latent_root, str(self.task), str(episode), f"{int(entry['timestep'])}.npy")
        latents = np.load(path, mmap_mode="r")
        if latents.shape != self.expected_shape:
            raise ValueError(f"{path}: shape {latents.shape}, expected {self.expected_shape}")
        sample["latent_3d_layers"] = np.asarray(latents[:, sample["agent_slot"]], dtype=np.float32)
        return sample


def collate_batch(samples: List[dict]) -> dict:
    obs = {
        "head_cam": torch.from_numpy(np.stack([s["head_cam"] for s in samples])),  # uint8
        "agent_pos": torch.tensor(np.stack([s["agent_pos"] for s in samples]), dtype=torch.float32),
    }
    for key in ("lang_embed", "latent_3d_layers"):
        if key in samples[0]:
            obs[key] = torch.tensor(np.stack([s[key] for s in samples]), dtype=torch.float32)
    return {
        "obs": obs,
        "action": torch.tensor(np.stack([s["action"] for s in samples]), dtype=torch.float32),
        "agent_slot": torch.tensor([s["agent_slot"] for s in samples], dtype=torch.long),
    }


# -- normalizer ------------------------------------------------------------

def _fit_normalizer(dataset: ArmDataset) -> LinearNormalizer:
    """Min/max ("limits") normalizer over every full trajectory, deduplicated per
    (task, episode, arm)."""
    seen, actions, qposes = set(), [], []
    for item in tqdm(dataset.items, desc="fit-normalizer", dynamic_ncols=True):
        entry, slot = item["entry"], int(item["agent_slot"])
        key = (entry["task"], int(entry["raw_episode_id"]), slot)
        if key in seen:
            continue
        seen.add(key)
        path = os.path.join(dataset.raw_root, entry["task"], f"{entry['task']}.h5")
        with h5py.File(path, "r") as h5f:
            act, qp = _arm_nodes(h5f[f"traj_{entry['raw_episode_id']}"], slot)
            actions.append(pad_or_trim(np.asarray(act[:]), dataset.action_dim))
            qposes.append(pad_or_trim(np.asarray(qp[:]), dataset.state_dim))
    normalizer = LinearNormalizer()
    normalizer.fit(
        data={"action": torch.from_numpy(np.concatenate(actions)).float(),
              "agent_pos": torch.from_numpy(np.concatenate(qposes)).float()},
        last_n_dims=1, mode="limits",
    )
    normalizer["head_cam"] = get_image_range_normalizer()
    return normalizer


def load_or_fit_normalizer(dataset: ArmDataset, cache_path: Optional[str], key: dict) -> LinearNormalizer:
    """Fit once and cache; a cache whose ``key`` differs is refitted."""
    if cache_path and os.path.exists(cache_path):
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cached.get("key") == key:
            normalizer = LinearNormalizer()
            normalizer.load_state_dict(cached["state_dict"])
            print(f"[normalizer] loaded {cache_path}")
            return normalizer
        print(f"[normalizer] cache key mismatch at {cache_path}; refitting")
    normalizer = _fit_normalizer(dataset)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        torch.save({"key": key, "state_dict": normalizer.state_dict()}, cache_path)
        print(f"[normalizer] cached to {cache_path}")
    return normalizer


def normalizer_key(data_path: str, raw_root: str, task: str, arm: int,
                   state_dim: int = 9, action_dim: int = 8) -> dict:
    return {"data_path": os.path.abspath(data_path), "raw_root": os.path.abspath(raw_root),
            "state_dim": int(state_dim), "action_dim": int(action_dim),
            "task": str(task), "arm": int(arm)}
