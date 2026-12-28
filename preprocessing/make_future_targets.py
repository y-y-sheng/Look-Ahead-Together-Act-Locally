"""
Build the Brain's future-frame alignment targets (t + N, default N = 8).

Given images at time t, we want the model to predict the VGGT latents of
frame t+N (same episode). Because `extract_vggt_features.py`
already computed VGGT features for every (episode, t) pair, we do not need
to recompute anything -- we only build:

  1. A new JSONL whose entries preserve `idx` but keep images at t.
     Tail frames (t+N past episode end) are PADDED to the episode's last
     frame, so every input row still has a target. `_future_meta.actual_N`
     records the true offset (< N when padded). No rows are dropped.
  2. A feature directory of relative symlinks
       <output_feature_dir>/{idx}/vggt.npz -> <source_feature_dir>/{target_idx}/vggt.npz
     so the trainer (which loads by input `idx`) pulls the t+N VGGT feature
     with zero code changes.

Usage:
    python preprocessing/make_future_targets.py --N 8 --source_jsonl <jsonl> \
        --source_feature_dir <vggt dir> --output_jsonl <out.jsonl> --output_feature_dir <dir>
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict

DATA_ROOT = os.environ.get("DATA_ROOT", "data")

IMAGE_RE = re.compile(r'traj_(\d+)/(\d+)_.*\.jpg$')


def parse_ep_t(image_path):
    m = IMAGE_RE.search(image_path)
    if not m:
        raise ValueError(f"Could not parse (ep, t) from image path: {image_path}")
    return int(m.group(1)), int(m.group(2))


def entry_key(entry):
    if 'task' in entry and 'episode_id' in entry and 'timestep' in entry:
        return entry['task'], int(entry['episode_id']), int(entry['timestep'])
    ep, t = parse_ep_t(entry['image_input'][0])
    return entry.get('task', ''), ep, t


def build_map(entries):
    """Return { (task, ep, t): idx } and per-episode frame counts."""
    idx_by_et = {}
    per_ep = defaultdict(list)
    for e in entries:
        task, ep, t = entry_key(e)
        key = (task, ep, t)
        if key in idx_by_et:
            raise ValueError(f"Duplicate {key} at idx {e['idx']} and {idx_by_et[key]}")
        idx_by_et[key] = e['idx']
        per_ep[(task, ep)].append(t)
    return idx_by_et, per_ep


def make_relative_symlink(link_path, target_path):
    """Create a symlink at `link_path` pointing relative to `target_path`. Idempotent."""
    link_dir = os.path.dirname(link_path)
    os.makedirs(link_dir, exist_ok=True)
    rel_target = os.path.relpath(target_path, start=link_dir)
    if os.path.islink(link_path):
        if os.readlink(link_path) == rel_target:
            return 'exists'
        os.unlink(link_path)
    elif os.path.exists(link_path):
        raise FileExistsError(f"{link_path} exists and is not a symlink")
    os.symlink(rel_target, link_path)
    return 'created'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--N', type=int, default=8,
                   help='Future offset in frames (default 8 = 400 ms @ 20 Hz).')
    p.add_argument('--source_jsonl', default=os.path.join(DATA_ROOT, 'robofactory_full.jsonl'))
    p.add_argument('--source_feature_dir',
                   default=os.path.join(DATA_ROOT, 'feature_vggt_robofactory_full'))
    p.add_argument('--output_jsonl', default=None,
                   help='Default: data/robofactory_full_future_N{N}.jsonl')
    p.add_argument('--output_feature_dir', default=None,
                   help='Default: data/feature_vggt_robofactory_full_future_N{N}')
    p.add_argument('--feature_filename', default='vggt.npz',
                   help="Per-frame npz filename inside <feature_dir>/<idx>/. "
                        "Use 'da3.npz' for Depth-Anything-3 features.")
    p.add_argument('--dry_run', action='store_true')
    args = p.parse_args()

    if args.output_jsonl is None:
        args.output_jsonl = os.path.join(DATA_ROOT, f'robofactory_full_future_N{args.N}.jsonl')
    if args.output_feature_dir is None:
        args.output_feature_dir = os.path.join(DATA_ROOT,
                                               f'feature_vggt_robofactory_full_future_N{args.N}')

    if not os.path.isfile(args.source_jsonl):
        sys.exit(f"Source JSONL not found: {args.source_jsonl}")
    if not os.path.isdir(args.source_feature_dir):
        sys.exit(f"Source feature dir not found: {args.source_feature_dir}")

    with open(args.source_jsonl, 'r') as f:
        entries = [json.loads(line) for line in f if line.strip()]
    print(f"Loaded {len(entries)} source entries from {args.source_jsonl}")

    idx_by_et, per_ep = build_map(entries)
    num_eps = len(per_ep)
    print(f"Parsed {num_eps} task episodes.")

    last_t_by_ep = {ep: max(ts) for ep, ts in per_ep.items()}

    kept = []
    padded = 0
    missing_src_feature = 0
    for e in entries:
        task, ep, t = entry_key(e)
        last_t = last_t_by_ep[(task, ep)]
        t_target = t + args.N
        if t_target > last_t:
            t_target = last_t  # pad: clamp to episode's last frame
            padded += 1
        target_idx = idx_by_et[(task, ep, t_target)]

        src_feature = os.path.join(args.source_feature_dir, str(target_idx), args.feature_filename)
        if not os.path.isfile(src_feature):
            missing_src_feature += 1
            continue

        new_entry = dict(e)  # keep idx / images / text unchanged
        new_entry['_future_meta'] = {
            'source_idx': e['idx'],
            'target_idx': target_idx,
            'task': task,
            'ep': ep,
            't': t,
            't_target': t_target,
            'actual_N': t_target - t,  # < N when padded, == N otherwise
            'padded': t_target != t + args.N,
        }
        kept.append(new_entry)

    print(f"  kept:   {len(kept)}")
    print(f"  padded (t+N clamped to last frame): {padded}")
    print(f"  dropped (target VGGT missing on disk): {missing_src_feature}")
    expected_pads = num_eps * args.N
    print(f"  expected pads (num_ep * N): {expected_pads}")

    if args.dry_run:
        print("[dry_run] Spot-checking up to 3 kept rows:")
        import random
        padded_rows = [e for e in kept if e['_future_meta']['padded']]
        normal_rows = [e for e in kept if not e['_future_meta']['padded']]
        sample = random.sample(normal_rows, min(2, len(normal_rows))) + \
                 random.sample(padded_rows, min(2, len(padded_rows)))
        for e in sample:
            fm = e['_future_meta']
            if not fm['padded']:
                assert fm['t_target'] - fm['t'] == args.N, fm
            tag = '[pad]' if fm['padded'] else '     '
            print(f"  {tag} idx={e['idx']}  ep={fm['ep']} t={fm['t']}->{fm['t_target']}  "
                  f"actual_N={fm['actual_N']}  target_idx={fm['target_idx']}")
        print("[dry_run] No files written.")
        return

    os.makedirs(os.path.dirname(args.output_jsonl), exist_ok=True)
    with open(args.output_jsonl, 'w') as f:
        for e in kept:
            f.write(json.dumps(e) + '\n')
    print(f"Wrote {len(kept)} entries to {args.output_jsonl}")

    created = 0
    existed = 0
    for e in kept:
        input_idx = e['idx']
        target_idx = e['_future_meta']['target_idx']
        # The symlink points at the whole target vggt.npz, so every key inside
        # rides along automatically -- including `feature_lastm` (Setting 2) when
        # the source features were extracted with --save_last_m > 1. No per-key
        # handling is needed here.
        link_path = os.path.join(args.output_feature_dir, str(input_idx), args.feature_filename)
        target_path = os.path.join(args.source_feature_dir, str(target_idx), args.feature_filename)
        status = make_relative_symlink(link_path, target_path)
        if status == 'created':
            created += 1
        else:
            existed += 1
    print(f"Symlinks: created={created}  already_present={existed}")
    print(f"Output feature dir: {args.output_feature_dir}")


if __name__ == '__main__':
    main()
