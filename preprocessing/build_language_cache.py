"""Build the frozen language-instruction embedding cache for the Action Experts.

Runs the frozen SigLIP text tower ONCE, offline, over the handful of distinct
task instructions and writes a fingerprinted cache. Ordinary training then only
loads a tensor — the encoder is never constructed again.

    python preprocessing/build_language_cache.py --tasks LiftBarrier --cache_dir $DATA_ROOT/lang_cache

The training scripts find a cache by its fingerprint, which includes
--revision: leave it unset (as for the released caches) or pass the same
value to training as --lang_revision.
    (needs `sentencepiece` for the SigLIP tokenizer)

Why the tokenizer settings are pinned
-------------------------------------
SigLIP is trained with fixed-length padded text and its pooled output is read at
the LAST position (final_layer_norm -> last token -> head). Dynamic padding
therefore produces a *different* vector for the same sentence. This script pins
``padding="max_length"``, records it in the fingerprint, and refuses to write a
cache if any instruction would actually be truncated.

Checkpoint note: SigLIP v1 ``siglip-so400m-patch14-224`` caps at 16 text
positions; SigLIP 2 allows 64. Both are 1152-d. The default is SigLIP 2 so that
longer, per-phase instructions remain possible later.
"""

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from brainpolicy.policy.language import (  # noqa: E402
    CACHE_SCHEMA_VERSION,
    DEFAULT_DTYPE,
    DEFAULT_ENCODER_ID,
    DEFAULT_LAYER,
    DEFAULT_MAX_LENGTH,
    DEFAULT_PADDING,
    DEFAULT_POOLING,
    DEFAULT_TRUNCATION,
    build_spec,
    cache_path,
    default_cache_dir,
    fingerprint,
    instructions_for,
    text_sha,
    verify_against_jsonl,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder_id", default=DEFAULT_ENCODER_ID,
                        help="HF id of the SigLIP checkpoint whose TEXT tower is used. "
                             "Default SigLIP 2 SO400M (64 text positions, 1152-d). "
                             "SigLIP v1 'google/siglip-so400m-patch14-224' caps at 16.")
    parser.add_argument("--revision", default=None,
                        help="Optional HF revision/commit to pin. Recorded in the fingerprint, so pass "
                             "the same value as --lang_revision when training (default: unset, like "
                             "the released caches).")
    parser.add_argument("--max_length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--padding", default=DEFAULT_PADDING,
                        choices=["max_length", "longest"],
                        help="SigLIP expects 'max_length'; 'longest' is offered only so the "
                             "tests can demonstrate that it changes the embedding.")
    parser.add_argument("--pooling", default=DEFAULT_POOLING,
                        choices=["siglip_pooler", "mean"],
                        help="'siglip_pooler' = the model's native pooler_output "
                             "(final_layer_norm -> last token -> head). 'mean' = mean over "
                             "non-pad token states, for ablation.")
    parser.add_argument("--dtype", default=DEFAULT_DTYPE, choices=["float32"],
                        help="Cache dtype. fp32 only: these are a handful of vectors and "
                             "the DP runs in fp32.")
    parser.add_argument("--tasks", nargs="*", default=None,
                        help="Tasks to embed. Default: every task in TASK_INSTRUCTIONS.")
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--verify_jsonl", default="",
                        help="Cross-check that the dataset's text_input matches "
                             "TASK_INSTRUCTIONS. Pass '' to skip.")
    parser.add_argument("--device", default="cpu",
                        help="The encoder is tiny and runs on a handful of strings; CPU is fine.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_revision(encoder_id, revision):
    """The concrete commit sha the requested revision points to (for the log only)."""
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(encoder_id, revision=revision)
        return info.sha
    except Exception as exc:  # offline / private / no hub — record what we know
        print(f"[lang-cache] could not resolve revision for {encoder_id}: {exc}")
        return revision


def main():
    args = parse_args()
    cache_dir = args.cache_dir or default_cache_dir()

    tasks = args.tasks
    instructions = instructions_for(tasks)

    if args.verify_jsonl:
        if os.path.isfile(args.verify_jsonl):
            observed = verify_against_jsonl(args.verify_jsonl)
            print(f"[lang-cache] dataset agrees with TASK_INSTRUCTIONS "
                  f"for {len(observed)} tasks ({args.verify_jsonl})")
        else:
            print(f"[lang-cache] skipping dataset check, not found: {args.verify_jsonl}")

    # Import here so `language_cache` stays importable in envs without the
    # encoder deps — the training path must never need them.
    try:
        from transformers import AutoTokenizer, SiglipTextModel
    except ImportError as exc:
        raise SystemExit(
            f"cannot import the SigLIP text tower: {exc}\n"
            "This script (and only this script) needs the encoder deps: "
            "`sentencepiece` for the SigLIP tokenizer."
        )

    # The spec records the revision as requested (not the resolved sha): training
    # rebuilds the same spec from --lang_revision to find this cache.
    revision = args.revision
    resolved = resolve_revision(args.encoder_id, args.revision)
    spec = build_spec(
        encoder_id=args.encoder_id,
        revision=revision,
        tokenizer_id=args.encoder_id,
        max_length=args.max_length,
        padding=args.padding,
        truncation=DEFAULT_TRUNCATION,
        pooling=args.pooling,
        layer=DEFAULT_LAYER,
        dtype=args.dtype,
    )
    fp = fingerprint(spec, instructions)
    out_path = cache_path(cache_dir, fp)
    if os.path.isfile(out_path) and not args.overwrite:
        print(f"[lang-cache] already up to date: {out_path}")
        print(f"[lang-cache] fingerprint {fp}")
        return

    print(f"[lang-cache] encoder   {args.encoder_id} (revision {revision}, currently {resolved})")
    print(f"[lang-cache] tasks     {sorted(instructions)}")
    print(f"[lang-cache] tokenizer padding={args.padding} max_length={args.max_length} "
          f"truncation={DEFAULT_TRUNCATION}")

    tokenizer = AutoTokenizer.from_pretrained(args.encoder_id, revision=args.revision)
    model = SiglipTextModel.from_pretrained(args.encoder_id, revision=args.revision)
    model = model.to(args.device).eval()
    for param in model.parameters():
        param.requires_grad_(False)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable:
        raise RuntimeError(f"language encoder has {trainable} trainable params; must be frozen")
    print(f"[lang-cache] encoder frozen: {sum(p.numel() for p in model.parameters()):,} params, "
          f"training={model.training}")

    # Refuse to silently truncate: tokenize once WITHOUT truncation and compare.
    for task, text in sorted(instructions.items()):
        raw_len = len(tokenizer(text, add_special_tokens=True)["input_ids"])
        if raw_len > args.max_length:
            raise ValueError(
                f"instruction for {task!r} needs {raw_len} tokens but max_length is "
                f"{args.max_length}; it would be silently truncated. Use a checkpoint "
                "with a longer text context (SigLIP 2 allows 64) or raise --max_length."
            )
        print(f"[lang-cache]   {task:<24} {raw_len:>3} tokens  {text!r}")

    entries = {}
    with torch.no_grad():
        for task, text in sorted(instructions.items()):
            batch = tokenizer(
                [text],
                padding=args.padding,
                max_length=args.max_length,
                truncation=DEFAULT_TRUNCATION,
                return_tensors="pt",
            ).to(args.device)
            # SigLIP's tokenizer returns input_ids ONLY: the model is trained on
            # fixed-length padded text and takes no attention mask, so `batch`
            # has no "attention_mask" key and `model(**batch)` must stay as-is
            # (synthesising one and passing it would change the pooled vector).
            # The mask below is reconstructed purely for the `mean` ablation and
            # for provenance in the cache file.
            out = model(**batch)

            attn_mask = batch.get("attention_mask")
            if attn_mask is None:
                pad_id = tokenizer.pad_token_id
                ids = batch["input_ids"]
                attn_mask = (
                    torch.ones_like(ids)
                    if pad_id is None
                    else (ids != pad_id).long()
                )

            if args.pooling == "siglip_pooler":
                pooled = out.pooler_output[0]
            else:
                mask = attn_mask[0].unsqueeze(-1).to(out.last_hidden_state.dtype)
                pooled = (out.last_hidden_state[0] * mask).sum(0) / mask.sum().clamp_min(1.0)

            entries[task] = {
                "text": text,
                "text_sha": text_sha(text),
                "pooled": pooled.float().cpu().clone(),
                "tokens": out.last_hidden_state[0].float().cpu().clone(),
                "attn_mask": attn_mask[0].cpu().clone(),
            }

    dim = entries[next(iter(entries))]["pooled"].shape[-1]
    payload = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "fingerprint": fp,
        "spec": spec,
        "dim": int(dim),
        "entries": entries,
    }

    os.makedirs(cache_dir, exist_ok=True)
    tmp_path = f"{out_path}.tmp.{os.getpid()}"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, out_path)

    print(f"[lang-cache] wrote {out_path}")
    print(f"[lang-cache] fingerprint {fp}")
    print(f"[lang-cache] pooled dim  {dim}")
    print(f"[lang-cache] spec {json.dumps(spec, sort_keys=True)}")


if __name__ == "__main__":
    main()
