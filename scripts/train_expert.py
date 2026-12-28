"""Stage B / Stage C: train one (task, arm) Action Expert with guidance adapters.

Stage B (``--unfreeze none``): start from the shared Stage-A expert, install
this arm's normalizer and instruction, freeze the whole expert and train only
the 12 zero-initialized guidance adapters.

Stage C (``--unfreeze all --resume <stage-B checkpoint>``): continue from
Stage B with the whole expert unfrozen. The Brain is never trained here; its
latents come from the cache written by ``scripts/cache_latents.py``.

    python scripts/train_expert.py --task LiftBarrier --arm 0 \
        --source_ae $MODELS_ROOT/stage_a/ae_shared.pt \
        --data_path $DATA_ROOT/eval6_future8.jsonl \
        --raw_root $DATASET_V2_ROOT --decoded_root $DATA_ROOT/decoded/raw \
        --latent_root $DATA_ROOT/brain_latents \
        --lang_cache_dir $DATA_ROOT/lang_cache \
        --normalizer_cache $DATA_ROOT/normalizers/{task}_arm{arm}.pt \
        --save_model_path $MODELS_ROOT/stage_b --epochs 50 --unfreeze none
"""

import argparse
import copy
import hashlib
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from brainpolicy import third_party  # noqa: F401,E402
from brainpolicy.policy import guidance, language  # noqa: E402
from brainpolicy.policy.action_expert import ActionExpert  # noqa: E402
from brainpolicy.policy.data import (  # noqa: E402
    TaskArmLatentDataset, collate_batch, load_or_fit_normalizer, move_to_device,
    normalizer_key, read_cache_meta, to_float_images,
)
from diffusion_policy.model.diffusion.ema_model import EMAModel  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--arm", type=int, required=True)
    p.add_argument("--source_ae", default=None, help="Stage-A checkpoint (Stage B start point)")
    p.add_argument("--resume", default=None,
                   help="Continue from a Stage-B/C checkpoint of this (task, arm).")
    p.add_argument("--unfreeze", choices=["none", "all"], default="none",
                   help="none = Stage B (adapters only); all = Stage C (whole expert)")
    p.add_argument("--data_path", required=True)
    p.add_argument("--raw_root", required=True)
    p.add_argument("--decoded_root", default=None)
    p.add_argument("--latent_root", required=True)
    p.add_argument("--lang_cache_dir", required=True)
    p.add_argument("--lang_revision", default=None,
                   help="SigLIP 2 revision recorded in the language cache (the released caches use None).")
    p.add_argument("--normalizer_cache", default=None,
                   help="May contain {task} and {arm}.")
    p.add_argument("--save_model_path", required=True)
    p.add_argument("--adapter_width", type=int, default=128)
    p.add_argument("--adapter_heads", type=int, default=4)
    p.add_argument("--epochs", type=int, required=True, help="epochs to run in THIS invocation")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=12)
    p.add_argument("--prefetch_factor", type=int, default=4)
    p.add_argument("--save_every_epochs", type=int, default=10)
    p.add_argument("--logging_steps", type=int, default=50)
    p.add_argument("--max_steps", type=int, default=-1)
    args = p.parse_args()
    if (args.source_ae is None) == (args.resume is None):
        p.error("give exactly one of --source_ae (new Stage B) or --resume")
    if args.normalizer_cache:
        args.normalizer_cache = args.normalizer_cache.format(task=args.task, arm=args.arm)
    return args


def state_sha256(module) -> str:
    digest = hashlib.sha256()
    state = module.state_dict()
    for key in sorted(state):
        digest.update(key.encode("utf-8"))
        digest.update(np.ascontiguousarray(state[key].detach().cpu().numpy()).tobytes())
    return digest.hexdigest()


def set_trainable(policy: ActionExpert, unfreeze: str):
    for param in policy.parameters():
        param.requires_grad_(False)
    if unfreeze == "none":
        policy.eval()
        return []
    for name, param in policy.named_parameters():
        # Normalizer entries are statistics, not weights.
        if not name.startswith("normalizer.") and not name.endswith("_dummy_variable"):
            param.requires_grad_(True)
    policy.train()
    return [p for p in policy.parameters() if p.requires_grad]


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    cache_meta = read_cache_meta(args.latent_root)
    cache_layers = [int(l) for l in cache_meta["extract_layers"]]
    latent_dim = int(cache_meta["latent_dim"])

    spec = language.build_spec(revision=args.lang_revision)
    lang_payload = language.load_language_cache(args.lang_cache_dir, spec,
                                                language.instructions_for([args.task]))
    lang_embedding = language.pooled_embedding(lang_payload, args.task)
    lang_dim = int(lang_embedding.shape[-1])

    resume, prior_epochs = None, 0
    if args.resume:
        resume = torch.load(args.resume, map_location="cpu", weights_only=False)
        if (resume["task"], int(resume["arm"])) != (args.task, args.arm):
            raise SystemExit(f"{args.resume} belongs to {resume['task']} arm{resume['arm']}")
        policy = ActionExpert(lang_dim=lang_dim)
        policy.load_state_dict(resume["dp"], strict=True)
        policy.to(device)
        source = {"lang_fingerprint": resume.get("source_lang_fingerprint"),
                  "tasks": resume.get("source_tasks"), "path": resume.get("source_ckpt")}
        prior_epochs = int(resume.get("total_epochs", resume.get("epoch", 0)))
        print(f"[resume] {args.resume}: {prior_epochs} epochs done (unfreeze={resume.get('unfreeze')})")
        dataset = TaskArmLatentDataset(args.data_path, args.raw_root, args.latent_root, args.task,
                                       args.arm, decoded_root=args.decoded_root)
    else:
        source_ckpt = torch.load(args.source_ae, map_location="cpu", weights_only=False)
        policy = ActionExpert(lang_dim=lang_dim)
        # Load the shared weights FIRST: LinearNormalizer replaces (not merges)
        # its contents on load, so this arm's statistics are installed after.
        shared = {k: v for k, v in source_ckpt["dp_ema"].items()
                  if not k.startswith("normalizer.") and k != "lang_embed"}
        missing, unexpected = policy.load_state_dict(shared, strict=False)
        stray = [m for m in missing if not (m.startswith("normalizer.") or m == "lang_embed")]
        if unexpected or stray:
            raise SystemExit(f"Stage-A checkpoint mismatch: missing={stray[:5]} unexpected={unexpected[:5]}")
        source = {"lang_fingerprint": source_ckpt.get("lang_fingerprint"),
                  "tasks": source_ckpt.get("tasks"), "path": os.path.abspath(args.source_ae)}
        dataset = TaskArmLatentDataset(args.data_path, args.raw_root, args.latent_root, args.task,
                                       args.arm, decoded_root=args.decoded_root)
        normalizer = load_or_fit_normalizer(
            dataset, args.normalizer_cache,
            normalizer_key(args.data_path, args.raw_root, args.task, args.arm))
        policy.set_normalizer(normalizer)
        policy.set_language_embedding(lang_embedding)
        policy.to(device)

    adapters = guidance.build_guidance_adapters(
        policy, cache_layers, guidance_dim=latent_dim, width=args.adapter_width,
        num_heads=args.adapter_heads).to(device)
    if resume is not None:
        if resume["gadapt_config"]["cache_layers"] != cache_layers:
            raise SystemExit("resume checkpoint was trained on a different latent cache layout")
        adapters.load_state_dict(resume["gadapt"])       # raw weights, not the EMA

    same_stage = resume is not None and resume.get("unfreeze", "none") == args.unfreeze
    # The EMA copy of the policy is taken before the hooks are attached.
    ema_policy = copy.deepcopy(policy).to(device)
    if resume is not None and resume.get("dp_ema") is not None:
        ema_policy.load_state_dict(resume["dp_ema"])
        ema_policy.to(device)
    guidance.attach(policy, adapters)

    base_sha = state_sha256(policy)
    policy_params = set_trainable(policy, args.unfreeze)
    adapter_params = list(adapters.parameters())
    optimizer = torch.optim.AdamW(adapter_params + policy_params, lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    if same_stage and resume.get("optimizer") is not None:
        optimizer.load_state_dict(resume["optimizer"])
    print(f"[expert] {args.task} arm{args.arm}: unfreeze={args.unfreeze} "
          f"adapters={sum(p.numel() for p in adapter_params):,} "
          f"expert-trainable={sum(p.numel() for p in policy_params):,}")

    ema_adapters = copy.deepcopy(adapters).to(device)
    if same_stage:
        ema_adapters.load_state_dict(resume["gadapt_ema"])
    for module in (ema_adapters, ema_policy):
        module.eval()
        for param in module.parameters():
            param.requires_grad_(False)
    ema_kwargs = dict(update_after_step=0, inv_gamma=1.0, power=0.75, min_value=0.0, max_value=0.9999)
    ema = EMAModel(model=ema_adapters, **ema_kwargs)
    # The expert's EMA exists only when the expert itself is trained (Stage C).
    ema_pol = EMAModel(model=ema_policy, **ema_kwargs) if args.unfreeze != "none" else None
    if resume is not None and resume.get("ema_optimization_step") is not None:
        for e in filter(None, (ema, ema_pol)):
            e.optimization_step = int(resume["ema_optimization_step"])

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, collate_fn=collate_batch,
                        pin_memory=torch.cuda.is_available(), persistent_workers=args.num_workers > 0,
                        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
                        drop_last=False)
    print(f"[data] {len(dataset)} samples for ({args.task}, arm{args.arm})")
    os.makedirs(args.save_model_path, exist_ok=True)
    ckpt_path = os.path.join(args.save_model_path, f"dp_{args.task}_arm{args.arm}.pt")

    def save(epoch):
        ema_step = ema.optimization_step
        torch.save({
            "dp": policy.state_dict(),
            **({"dp_ema": ema_policy.state_dict()} if ema_pol is not None else {}),
            "gadapt": adapters.state_dict(),
            "gadapt_ema": ema_adapters.state_dict(),
            "gadapt_config": adapters.config(),
            "optimizer": optimizer.state_dict(),
            "total_epochs": prior_epochs + epoch,
            "epoch": epoch,
            "ema_decay": ema.decay,
            "ema_optimization_step": ema_step,
            "normalizer": policy.normalizer.state_dict(),
            "args": vars(args),
            "task": args.task,
            "arm": args.arm,
            "cache_meta": cache_meta,
            "lang_fingerprint": lang_payload["fingerprint"],
            "lang_dim": lang_dim,
            "unfreeze": args.unfreeze,
            "source_ckpt": source["path"],
            "source_lang_fingerprint": source["lang_fingerprint"],
            "source_tasks": source["tasks"],
        }, ckpt_path)

    global_step, stop = 0, False
    try:
        for epoch in range(args.epochs):
            adapters.train()
            if args.unfreeze != "none":
                policy.train()
            running, seen = 0.0, 0
            for batch in loader:
                batch = move_to_device(batch, device)
                batch["obs"]["head_cam"] = to_float_images(batch["obs"]["head_cam"])
                # Guidance is set once per step, before the U-Net runs.
                adapters.set_guidance(batch["obs"]["latent_3d_layers"])
                loss = policy.compute_loss(batch)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                ema.step(adapters)
                if ema_pol is not None:
                    ema_pol.step(policy)
                running += float(loss.detach().cpu())
                seen += 1
                global_step += 1
                if global_step % args.logging_steps == 0:
                    print(f"[expert] epoch {epoch + 1} step {global_step} loss {float(loss):.5f}", flush=True)
                if 0 < args.max_steps <= global_step:
                    stop = True
                    break
            print(f"[expert] epoch {epoch + 1}/{args.epochs} (total {prior_epochs + epoch + 1}) "
                  f"mean loss {running / max(seen, 1):.5f}", flush=True)
            if (epoch + 1) % args.save_every_epochs == 0 or epoch + 1 == args.epochs or stop:
                save(epoch + 1)
            if stop:
                break
    finally:
        guidance.detach(policy)

    moved = state_sha256(policy) != base_sha
    if args.unfreeze == "none" and moved:
        raise SystemExit("the frozen Action Expert changed during Stage B")
    print(f"[expert] wrote {ckpt_path}")


if __name__ == "__main__":
    main()
