"""Frozen language-instruction embeddings for the Action Experts.

Each Action Expert conditions on a precomputed, detached embedding of its
task's instruction. The encoder (SigLIP 2 text tower) runs once offline
(``preprocessing/build_language_cache.py``) and is never instantiated during
training; training only loads a tensor from a fingerprinted cache.

With one expert per (task, arm) the embedding is constant within an expert.
It matters for the shared Stage-A expert, which pools three single-robot tasks
and needs a per-sample instruction to tell them apart.

``padding="max_length"`` is load-bearing: SigLIP reads its pooled output at
the last position, so dynamic padding yields a different vector.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, Optional

import torch


CACHE_SCHEMA_VERSION = 1

# Default encoder spec. Every field here changes the embedding, so every field
# is fingerprinted; changing any of them invalidates existing caches AND every
# DP checkpoint built against them.
DEFAULT_ENCODER_ID = "google/siglip2-so400m-patch14-224"
DEFAULT_MAX_LENGTH = 64
DEFAULT_PADDING = "max_length"
DEFAULT_TRUNCATION = True
DEFAULT_POOLING = "siglip_pooler"  # final_layer_norm -> last token -> head
DEFAULT_LAYER = -1                 # last encoder layer
DEFAULT_DTYPE = "float32"

# Canonical task -> instruction mapping (the 6 evaluation tasks and the 3
# single-robot pretraining tasks). `verify_against_jsonl` checks that the
# converted dataset's `text_input` agrees with it.
TASK_INSTRUCTIONS: Dict[str, str] = {
    "CameraAlignment": "Multiple robots perform camera alignment.",
    "LiftBarrier": "Two robots collaboratively lift a barrier.",
    "PickMeat": "A robot picks meat.",
    "PlaceFood": "Two robots collaboratively place food.",
    "StackCube": "A robot stacks a cube.",
    "StrikeCube": "A robot strikes a cube.",
    "TakePhoto": "Multiple robots take a photo.",
    "ThreeRobotsStackCube": "Three robots stack a cube.",
    "TwoRobotsStackCube": "Two robots stack a cube.",
}

def default_cache_dir() -> str:
    return os.path.join(os.environ.get("DATA_ROOT", "data"), "lang_cache")


def build_spec(
    encoder_id: str = DEFAULT_ENCODER_ID,
    revision: Optional[str] = None,
    tokenizer_id: Optional[str] = None,
    tokenizer_sha: Optional[str] = None,
    max_length: int = DEFAULT_MAX_LENGTH,
    padding: str = DEFAULT_PADDING,
    truncation: bool = DEFAULT_TRUNCATION,
    pooling: str = DEFAULT_POOLING,
    layer: int = DEFAULT_LAYER,
    dtype: str = DEFAULT_DTYPE,
) -> Dict:
    """Every input that affects the embedding, in one dict."""
    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "encoder_id": encoder_id,
        "revision": revision,
        "tokenizer_id": tokenizer_id if tokenizer_id is not None else encoder_id,
        "tokenizer_sha": tokenizer_sha,
        "max_length": int(max_length),
        "padding": padding,
        "truncation": bool(truncation),
        "pooling": pooling,
        "layer": int(layer),
        "dtype": dtype,
    }


def text_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fingerprint(spec: Dict, instructions: Dict[str, str]) -> str:
    """sha256 over the spec plus every (task, instruction) pair.

    Sorted and separator-normalised so the digest is stable across dict
    ordering and json formatting.
    """
    payload = {
        "spec": {k: spec[k] for k in sorted(spec)},
        "instructions": {k: instructions[k] for k in sorted(instructions)},
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def cache_path(cache_dir: str, fp: str) -> str:
    return os.path.join(cache_dir, f"{fp}.pt")


def instructions_for(tasks=None) -> Dict[str, str]:
    """Instruction subset for ``tasks`` (default: all known tasks)."""
    if tasks is None:
        return dict(TASK_INSTRUCTIONS)
    missing = [t for t in tasks if t not in TASK_INSTRUCTIONS]
    if missing:
        raise KeyError(
            f"no instruction registered for {missing}; add them to "
            "TASK_INSTRUCTIONS"
        )
    return {t: TASK_INSTRUCTIONS[t] for t in tasks}


def verify_against_jsonl(jsonl_path: str, limit: Optional[int] = None) -> Dict[str, str]:
    """Check the dataset's ``text_input`` agrees with ``TASK_INSTRUCTIONS``.

    The mapping is duplicated across the repo; rather than trust that, read what
    the data actually says and fail loudly on drift. Returns the observed
    task -> text mapping.
    """
    observed: Dict[str, str] = {}
    with open(jsonl_path, "r", encoding="utf-8") as handle:
        for i, line in enumerate(handle):
            if limit is not None and i >= limit:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            task, text = row.get("task"), row.get("text_input")
            if task is None or text is None:
                continue
            if task in observed and observed[task] != text:
                raise ValueError(
                    f"task {task!r} has more than one text_input in {jsonl_path}: "
                    f"{observed[task]!r} vs {text!r}. The task->instruction mapping is "
                    "not one-to-one; the pooled cache assumes it is."
                )
            observed[task] = text

    mismatched = {
        task: (TASK_INSTRUCTIONS.get(task), text)
        for task, text in observed.items()
        if TASK_INSTRUCTIONS.get(task) != text
    }
    if mismatched:
        raise ValueError(
            "dataset text_input disagrees with TASK_INSTRUCTIONS for "
            f"{list(mismatched)}: {mismatched}"
        )
    return observed


def load_language_cache(
    cache_dir: str,
    spec: Dict,
    instructions: Dict[str, str],
    expected_fingerprint: Optional[str] = None,
) -> Dict:
    """Load and validate a cache. Never constructs the encoder.

    Raises with an actionable message when the cache is missing or stale, rather
    than silently regenerating (which would hide an encoder/tokenizer change
    behind a training run).
    """
    fp = fingerprint(spec, instructions)
    if expected_fingerprint is not None and expected_fingerprint != fp:
        raise ValueError(
            "language-cache fingerprint mismatch: the checkpoint was trained with "
            f"{expected_fingerprint}, the current spec/instructions hash to {fp}. "
            "Either restore the original encoder settings or retrain the DP."
        )
    path = cache_path(cache_dir, fp)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"no language cache at {path}. Build it first:\n"
            f"  python preprocessing/build_language_cache.py --encoder_id {spec['encoder_id']}"
        )
    payload = torch.load(path, map_location="cpu", weights_only=False)

    if payload.get("schema_version") != CACHE_SCHEMA_VERSION:
        raise ValueError(
            f"{path} has schema_version {payload.get('schema_version')}, "
            f"expected {CACHE_SCHEMA_VERSION}; rebuild the cache"
        )
    if payload.get("fingerprint") != fp:
        raise ValueError(
            f"{path} records fingerprint {payload.get('fingerprint')} but its filename "
            f"implies {fp}; the cache file is corrupt or was renamed"
        )
    for task, text in instructions.items():
        entry = payload["entries"].get(task)
        if entry is None:
            raise KeyError(f"{path} has no entry for task {task!r}; rebuild the cache")
        if entry["text_sha"] != text_sha(text):
            raise ValueError(
                f"{path} entry for {task!r} was built from a different instruction "
                f"({entry['text']!r} vs {text!r}); rebuild the cache"
            )
    return payload


def pooled_embedding(payload: Dict, task: str) -> torch.Tensor:
    """The frozen ``[D]`` conditioning vector for one task, detached."""
    entry = payload["entries"].get(task)
    if entry is None:
        raise KeyError(f"language cache has no entry for task {task!r}")
    return entry["pooled"].detach().clone()
