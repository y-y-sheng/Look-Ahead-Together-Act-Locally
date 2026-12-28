"""
Convert RoboFactory demonstrations (.h5) into the jsonl + JPEG layout used for training.

Each JSONL row keeps every available input view in a fixed per-task order. Agent
views are supervised; the task-specific global view is included in `image_input`
for VGGT reconstruction context but excluded from direct latent supervision.

Outputs (paths given on the command line):
  <image_output_dir>/<task>/<traj_N>/<t>_<camera>.jpg   (224x224, LANCZOS, JPEG q95)
  <train_jsonl>, <idx_jsonl>
"""

import argparse
import json
import os
from itertools import zip_longest

import h5py
from PIL import Image
from tqdm import tqdm

DATA_ROOT = os.environ.get("DATA_ROOT", "data")
DATASET_BASE = os.environ.get("DATASET_V1_ROOT", "")

IMAGE_OUTPUT_DIR = os.path.join(DATA_ROOT, "robofactory_images_full")
TRAIN_JSONL_PATH = os.path.join(DATA_ROOT, "robofactory_full.jsonl")
IDX_JSONL_PATH = os.path.join(DATA_ROOT, "robofactory_full_idx.jsonl")
SHARD_DIR = os.path.join(DATA_ROOT, "robofactory_full_shards")
MAX_SUPERVISED_VIEWS = 4

TASK_TEXTS = {
    "CameraAlignment": "Multiple robots perform camera alignment.",
    "LiftBarrier": "Two robots collaboratively lift a barrier.",
    "LongPipelineDelivery": "Multiple robots perform long pipeline delivery.",
    "PassShoe": "Two robots pass a shoe.",
    "PickMeat": "A robot picks meat.",
    "PlaceFood": "Two robots collaboratively place food.",
    "StackCube": "A robot stacks a cube.",
    "StrikeCube": "A robot strikes a cube.",
    "TakePhoto": "Multiple robots take a photo.",
    "ThreeRobotsStackCube": "Three robots stack a cube.",
    "TwoRobotsStackCube": "Two robots stack a cube.",
}

# Fixed per-task camera order. The global view index is an explicit task mapping,
# not inferred from camera names.
TASK_CAMERA_ORDER = {
    "CameraAlignment": [
        "head_camera_agent0",
        "head_camera_agent1",
        "head_camera_agent2",
        "head_camera_global",
    ],
    "LiftBarrier": ["head_camera_agent0", "head_camera_agent1", "head_camera_global"],
    "LongPipelineDelivery": [
        "head_camera_agent0",
        "head_camera_agent1",
        "head_camera_agent2",
        "head_camera_agent3",
        "head_camera_global",
    ],
    "PassShoe": ["head_camera_agent0", "head_camera_agent1", "head_camera_global"],
    "PickMeat": ["head_camera"],
    "PlaceFood": ["head_camera_agent0", "head_camera_agent1", "head_camera_global"],
    "StackCube": ["head_camera"],
    "StrikeCube": ["head_camera"],
    "TakePhoto": [
        "head_camera_agent0",
        "head_camera_agent1",
        "head_camera_agent2",
        "head_camera_agent3",
        "head_camera_global",
    ],
    "ThreeRobotsStackCube": [
        "head_camera_agent0",
        "head_camera_agent1",
        "head_camera_agent2",
        "head_camera_global",
    ],
    "TwoRobotsStackCube": ["head_camera_agent0", "head_camera_agent1", "head_camera_global"],
}

GLOBAL_VIEW_INDEX_BY_TASK = {
    "CameraAlignment": 3,
    "LiftBarrier": 2,
    "LongPipelineDelivery": 4,
    "PassShoe": 2,
    "PickMeat": None,
    "PlaceFood": 2,
    "StackCube": None,
    "StrikeCube": None,
    "TakePhoto": 4,
    "ThreeRobotsStackCube": 3,
    "TwoRobotsStackCube": 2,
}


def camera_slug(camera_name):
    return camera_name.replace("head_camera_", "").replace("head_camera", "head")


def supervised_indices_for(task_name, camera_names):
    global_idx = GLOBAL_VIEW_INDEX_BY_TASK[task_name]
    supervised = [i for i in range(len(camera_names)) if i != global_idx]
    supervised = supervised[:MAX_SUPERVISED_VIEWS]
    valid_view_mask = [0.0] * MAX_SUPERVISED_VIEWS
    for slot in range(len(supervised)):
        valid_view_mask[slot] = 1.0
    return supervised, valid_view_mask, global_idx


def process_task(task_name, text_input, global_idx, train_entries, idx_entries, dataset_base, image_output_dir):
    h5_path = os.path.join(dataset_base, task_name, f"{task_name}.h5")
    json_path = os.path.join(dataset_base, task_name, f"{task_name}.json")
    if not os.path.isfile(h5_path) or not os.path.isfile(json_path):
        raise FileNotFoundError(f"[{task_name}] {h5_path} or {json_path} is missing "
                                f"(download the task or leave it out of --tasks)")

    with open(json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    episodes = meta["episodes"]
    print(f"\n[{task_name}] {len(episodes)} episodes")

    task_img_dir = os.path.join(image_output_dir, task_name)
    configured_cameras = TASK_CAMERA_ORDER[task_name]

    with h5py.File(h5_path, "r") as h5f:
        for ep_id in tqdm(range(len(episodes)), desc=task_name):
            ep_key = episodes[ep_id]["episode_id"]
            traj_key = f"traj_{ep_key}"
            if traj_key not in h5f:
                print(f"  Warning: {traj_key} not found, skipping")
                continue

            traj = h5f[traj_key]
            sensor_data = traj["obs"]["sensor_data"]
            camera_names = [name for name in configured_cameras if name in sensor_data]
            if not camera_names:
                print(f"  Warning: no configured cameras in {traj_key}, skipping")
                continue

            supervised, valid_view_mask, global_view_index = supervised_indices_for(task_name, camera_names)
            if len(supervised) == 0:
                print(f"  Warning: no supervised camera views in {traj_key}, skipping")
                continue

            timestep_count = sensor_data[camera_names[0]]["rgb"].shape[0]
            ep_img_dir = os.path.join(task_img_dir, f"traj_{ep_id}")
            os.makedirs(ep_img_dir, exist_ok=True)

            for t in range(timestep_count):
                image_paths = []
                for cam_name in camera_names:
                    rgb = sensor_data[cam_name]["rgb"][t]
                    img = Image.fromarray(rgb).resize((224, 224), Image.LANCZOS)
                    fname = f"{t}_{camera_slug(cam_name)}.jpg"
                    img_path = os.path.join(ep_img_dir, fname)
                    img.save(img_path, quality=95)
                    image_paths.append(img_path)

                entry = {
                    "idx": global_idx,
                    "task": task_name,
                    "episode_id": ep_id,
                    "raw_episode_id": ep_key,
                    "timestep": t,
                    "text_input": text_input,
                    "image_input": image_paths,
                    "camera_names": camera_names,
                    "global_view_index": global_view_index,
                    "supervised_view_indices": supervised,
                    "supervised_slot_indices": list(range(len(supervised))),
                    "valid_view_mask": valid_view_mask,
                }
                train_entries.append(entry)
                idx_entries.append(
                    {
                        "idx": global_idx,
                        "task": task_name,
                        "episode_id": ep_id,
                        "raw_episode_id": ep_key,
                        "timestep": t,
                        "image_input": image_paths,
                        "camera_names": camera_names,
                        "global_view_index": global_view_index,
                        "supervised_view_indices": supervised,
                        "supervised_slot_indices": list(range(len(supervised))),
                        "valid_view_mask": valid_view_mask,
                    }
                )
                global_idx += 1

    return global_idx


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset_base",
        default=DATASET_BASE,
        help="Raw RoboFactory dataset root.",
    )
    parser.add_argument(
        "--image_output_dir",
        default=IMAGE_OUTPUT_DIR,
        help="Directory for converted 224x224 images.",
    )
    parser.add_argument(
        "--train_jsonl",
        default=TRAIN_JSONL_PATH,
        help="Output training JSONL path.",
    )
    parser.add_argument(
        "--idx_jsonl",
        default=IDX_JSONL_PATH,
        help="Output index JSONL path.",
    )
    parser.add_argument(
        "--shard_dir",
        default=SHARD_DIR,
        help="Directory for per-task JSONL shards.",
    )
    parser.add_argument(
        "--start_idx",
        type=int,
        default=0,
        help="Starting idx for this conversion run.",
    )
    parser.add_argument(
        "--task",
        action="append",
        choices=sorted(TASK_TEXTS.keys()),
        help="Task to process. Can be repeated. Defaults to all tasks.",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=sorted(TASK_TEXTS.keys()),
        help="Tasks to process. Alternative to repeated --task.",
    )
    parser.add_argument(
        "--shard_only",
        action="store_true",
        help="Write per-task shards to --shard_dir instead of final JSONLs.",
    )
    parser.add_argument(
        "--merge_shards",
        action="store_true",
        help="Merge per-task shards from --shard_dir into final JSONLs and reassign global idx.",
    )
    return parser.parse_args()


def selected_tasks(args):
    tasks = []
    if args.tasks:
        tasks.extend(args.tasks)
    if args.task:
        tasks.extend(args.task)
    if not tasks:
        return list(TASK_TEXTS.keys())

    seen = set()
    ordered = []
    for task_name in tasks:
        if task_name not in seen:
            ordered.append(task_name)
            seen.add(task_name)
    return ordered


def ensure_parent_dir(path):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def write_jsonl(path, entries):
    ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry) + "\n")


def write_task_shards(task_name, train_entries, idx_entries, shard_dir):
    os.makedirs(shard_dir, exist_ok=True)
    train_path = os.path.join(shard_dir, f"{task_name}.jsonl")
    idx_path = os.path.join(shard_dir, f"{task_name}_idx.jsonl")
    write_jsonl(train_path, train_entries)
    write_jsonl(idx_path, idx_entries)
    print(f"[{task_name}] wrote {len(train_entries)} entries to {train_path}")
    print(f"[{task_name}] wrote {len(idx_entries)} idx entries to {idx_path}")


def merge_shards(task_names, shard_dir, train_jsonl_path, idx_jsonl_path):
    ensure_parent_dir(train_jsonl_path)
    ensure_parent_dir(idx_jsonl_path)

    global_idx = 0
    with open(train_jsonl_path, "w", encoding="utf-8") as train_out, open(
        idx_jsonl_path, "w", encoding="utf-8"
    ) as idx_out:
        for task_name in task_names:
            train_path = os.path.join(shard_dir, f"{task_name}.jsonl")
            idx_path = os.path.join(shard_dir, f"{task_name}_idx.jsonl")
            if not os.path.isfile(train_path):
                raise FileNotFoundError(f"Missing train shard for {task_name}: {train_path}")
            if not os.path.isfile(idx_path):
                raise FileNotFoundError(f"Missing idx shard for {task_name}: {idx_path}")

            task_count = 0
            with open(train_path, "r", encoding="utf-8") as train_in, open(
                idx_path, "r", encoding="utf-8"
            ) as idx_in:
                for train_line, idx_line in zip_longest(train_in, idx_in):
                    if train_line is None or idx_line is None:
                        raise ValueError(f"Shard line count mismatch for {task_name}")
                    if not train_line.strip() and not idx_line.strip():
                        continue
                    if not train_line.strip() or not idx_line.strip():
                        raise ValueError(f"Shard blank-line mismatch for {task_name}")
                    train_entry = json.loads(train_line)
                    idx_entry = json.loads(idx_line)
                    train_entry["idx"] = global_idx
                    idx_entry["idx"] = global_idx
                    train_out.write(json.dumps(train_entry) + "\n")
                    idx_out.write(json.dumps(idx_entry) + "\n")
                    global_idx += 1
                    task_count += 1
            print(f"[{task_name}] merged {task_count} entries")

    print(f"\nWrote {global_idx} entries to {train_jsonl_path}")
    print(f"Wrote {global_idx} entries to {idx_jsonl_path}")


def main():
    args = parse_args()
    task_names = selected_tasks(args)

    if args.merge_shards:
        merge_shards(task_names, args.shard_dir, args.train_jsonl, args.idx_jsonl)
        return

    os.makedirs(args.image_output_dir, exist_ok=True)

    global_idx = args.start_idx
    train_entries = []
    idx_entries = []

    for task_name in task_names:
        text_input = TASK_TEXTS[task_name]
        if args.shard_only:
            task_train_entries = []
            task_idx_entries = []
            process_task(
                task_name,
                text_input,
                0,
                task_train_entries,
                task_idx_entries,
                args.dataset_base,
                args.image_output_dir,
            )
            write_task_shards(task_name, task_train_entries, task_idx_entries, args.shard_dir)
        else:
            global_idx = process_task(
                task_name,
                text_input,
                global_idx,
                train_entries,
                idx_entries,
                args.dataset_base,
                args.image_output_dir,
            )

    if args.shard_only:
        return

    write_jsonl(args.train_jsonl, train_entries)
    print(f"\nWrote {len(train_entries)} entries to {args.train_jsonl}")

    write_jsonl(args.idx_jsonl, idx_entries)
    print(f"Wrote {len(idx_entries)} entries to {args.idx_jsonl}")


if __name__ == "__main__":
    main()
