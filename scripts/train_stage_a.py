"""Stage A: pretrain ONE shared, Brain-free Action Expert on single-robot tasks.

Every (task, arm) expert of Stage B/C starts from this checkpoint. The source
tasks (PickMeat, StackCube, StrikeCube) are disjoint from the six evaluation
tasks. Conditioning is local RGB, proprioception and a per-sample instruction
embedding (the pooled tasks must be told apart).

    python scripts/train_stage_a.py --data_path $DATA_ROOT/robofactory_singlerobot.jsonl \
        --raw_root $DATASET_V1_ROOT --lang_cache_dir $DATA_ROOT/lang_cache \
        --save_model_path $MODELS_ROOT/stage_a
"""

import argparse
import copy
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from brainpolicy import third_party  # noqa: F401,E402
from brainpolicy.policy import language  # noqa: E402
from brainpolicy.policy.action_expert import ActionExpert  # noqa: E402
from brainpolicy.policy.data import (  # noqa: E402
    MultiTaskArmDataset, collate_batch, load_or_fit_normalizer, move_to_device,
    normalizer_key, to_float_images,
)
from brainpolicy.tasks import SOURCE_TASKS  # noqa: E402
from diffusion_policy.model.diffusion.ema_model import EMAModel  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", required=True, help="pooled single-robot jsonl")
    p.add_argument("--raw_root", required=True, help="RoboFactory dataset root holding <Task>/<Task>.h5")
    p.add_argument("--decoded_root", default=None)
    p.add_argument("--tasks", nargs="+", default=list(SOURCE_TASKS))
    p.add_argument("--save_model_path", required=True)
    p.add_argument("--normalizer_cache", default=None)
    p.add_argument("--lang_cache_dir", required=True)
    p.add_argument("--lang_revision", default=None,
                   help="SigLIP 2 revision recorded in the language cache (the released caches use None).")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-6)
    p.add_argument("--num_workers", type=int, default=12)
    p.add_argument("--prefetch_factor", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_every_epochs", type=int, default=25)
    p.add_argument("--resume_checkpoint", default=None)
    p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--logging_steps", type=int, default=50)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    spec = language.build_spec(revision=args.lang_revision)
    instructions = language.instructions_for(list(args.tasks))
    payload = language.load_language_cache(args.lang_cache_dir, spec, instructions)
    language.verify_against_jsonl(args.data_path)
    embeddings = {t: language.pooled_embedding(payload, t).numpy() for t in args.tasks}
    lang_dim = int(next(iter(embeddings.values())).shape[0])

    dataset = MultiTaskArmDataset(args.data_path, args.raw_root, decoded_root=args.decoded_root,
                                  task_embeddings=embeddings)
    observed = sorted({it["entry"]["task"] for it in dataset.items})
    if set(observed) != set(args.tasks):
        raise ValueError(f"jsonl holds tasks {observed}, expected {sorted(args.tasks)}")
    if {int(it["agent_slot"]) for it in dataset.items} != {0}:
        raise ValueError("Stage-A source tasks must be single-robot")
    print(f"[stage-a] {len(dataset)} samples from {observed}")

    normalizer = load_or_fit_normalizer(
        dataset, args.normalizer_cache,
        normalizer_key(args.data_path, args.raw_root, "__singlerobot_pool__", 0))

    torch.manual_seed(args.seed)
    policy = ActionExpert(lang_dim=lang_dim)
    # The instruction is per-sample here; the lang_embed buffer stays zero and
    # each Stage-B/C expert installs its own.
    policy.set_normalizer(normalizer)
    policy.to(device)
    ema_policy = copy.deepcopy(policy).to(device).eval()
    for param in ema_policy.parameters():
        param.requires_grad_(False)
    ema = EMAModel(model=ema_policy, update_after_step=0, inv_gamma=1.0, power=0.75,
                   min_value=0.0, max_value=0.9999)

    start_epoch, ckpt = 0, None
    if args.resume_checkpoint:
        ckpt = torch.load(args.resume_checkpoint, map_location="cpu", weights_only=False)
        policy.load_state_dict(ckpt["dp"])
        ema_policy.load_state_dict(ckpt.get("dp_ema", ckpt["dp"]))
        start_epoch = int(ckpt.get("epoch", 0))
        if ckpt.get("ema_optimization_step") is not None:
            ema.optimization_step = int(ckpt["ema_optimization_step"])
        policy.to(device)
        ema_policy.to(device)

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, collate_fn=collate_batch,
                        pin_memory=torch.cuda.is_available(), persistent_workers=args.num_workers > 0,
                        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None)
    optimizer = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad],
                                  lr=args.learning_rate, weight_decay=args.weight_decay)
    if ckpt is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    os.makedirs(args.save_model_path, exist_ok=True)

    global_step = int(ckpt.get("global_step", start_epoch * len(loader))) if ckpt else 0
    del ckpt
    stop = False
    for epoch in range(start_epoch, args.epochs):
        policy.train()
        running, seen = 0.0, 0
        for batch in loader:
            batch = move_to_device(batch, device)
            batch["obs"]["head_cam"] = to_float_images(batch["obs"]["head_cam"])
            loss = policy(batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            ema.step(policy)
            running += float(loss.detach().cpu())
            seen += 1
            global_step += 1
            if global_step % args.logging_steps == 0:
                print(f"[stage-a] epoch {epoch + 1} step {global_step} loss {float(loss):.5f}", flush=True)
            if 0 < args.max_steps <= global_step:
                stop = True
                break
        print(f"[stage-a] epoch {epoch + 1}/{args.epochs} mean loss {running / max(seen, 1):.5f}", flush=True)
        if (epoch + 1) % args.save_every_epochs == 0 or epoch + 1 == args.epochs or stop:
            torch.save({
                "dp": policy.state_dict(), "dp_ema": ema_policy.state_dict(),
                "ema_decay": ema.decay, "ema_optimization_step": ema.optimization_step,
                "optimizer": optimizer.state_dict(), "global_step": global_step,
                "normalizer": policy.normalizer.state_dict(), "args": vars(args),
                "epoch": epoch + 1 if seen == len(loader) else epoch,
                "tasks": list(args.tasks), "lang_dim": lang_dim,
                "lang_fingerprint": payload["fingerprint"], "lang_spec": spec,
                "global_cond_dim": policy.global_cond_dim,
            }, os.path.join(args.save_model_path, "ae_shared.pt"))
        if stop:
            break


if __name__ == "__main__":
    main()
