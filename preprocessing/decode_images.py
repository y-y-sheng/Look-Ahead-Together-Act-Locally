"""Build a decode-friendly image cache for the DP data path.

Why this exists (all measured, job 228483 on the C_vggt line):
    h5_rgb_gzip is 88.4 % of __getitem__ (13,604 of 15,573 us/sample)
    pure-loader ceiling 791 samples/s vs 633 achieved in training
    worker scaling 2.76x from 4->12 (92 % efficient) => CPU-bound on inflate

The raw dataset's chunk shape is (13, 60, 80, 1), which is NOT a design choice:
h5py's guess_chunk((104,240,320,3), uint8) returns exactly that. Enabling gzip
forces chunking, and the author never passed `chunks=`, so a generic heuristic
picked a geometrically balanced tile. For our access pattern -- random timestep,
whole RGB frame -- it is the worst case: 48 chunks and 2.9 MB inflated to yield
230 KB, 12/13 of the decompressed timesteps thrown away.

Per (task, arm) a DP job touches ONE camera over 150 trajectories = ~3.3 GB
decoded, against a 200 GB job allocation, so the working set is page-cache
resident after the first epoch and trading storage for CPU is unambiguously
right. The codec choice is still measured rather than assumed -- see --codec.

Layout: one file per (task, camera), frames in trajectory-then-timestep order,
plus a sidecar index {traj_key: [offset, n_frames]}. __getitem__ becomes a
memmap slice.
"""
import argparse
import json
import os
import time

import h5py
import numpy as np

RAW_ROOT = os.environ.get("DATASET_V2_ROOT", "")
DEFAULT_OUT = os.path.join(os.environ.get("DATA_ROOT", "data"), "decoded_images")
TASKS = ["LiftBarrier", "PlaceFood", "TakePhoto", "ThreeRobotsStackCube",
         "TwoRobotsStackCube", "CameraAlignment"]


def traj_sort_key(k):
    return int(k.split("_")[1]) if k.startswith("traj_") else -1


def cameras_for(task, jsonl_path, include_global):
    """Which camera views a DP job will actually read for this task.

    Arms map to camera_names[arm]; global_view_index is never an arm view, so by
    default it is not decoded (it is only ever brain-side context).
    """
    cams, gidx = None, None
    with open(jsonl_path) as f:
        for line in f:
            e = json.loads(line)
            if e["task"] == task:
                cams, gidx = e["camera_names"], e.get("global_view_index")
                break
    if cams is None:
        raise ValueError(f"task {task} not present in {jsonl_path}")
    if include_global or gidx is None:
        return list(cams)
    return [c for i, c in enumerate(cams) if i != gidx]


def convert_task(task, out_root, jsonl_path, codec, include_global, verify_n,
                 raw_root=None):
    # The frames come from the h5, NOT from --jsonl (which only selects which
    # cameras to include). Without this override the cache is silently built
    # from the ORIGINAL dataset even when --jsonl points at a rebuilt one --
    # and --verify still passes, because it compares the cache against the
    # same h5 it just read. Verification proves faithfulness to the source,
    # never that the source was the right one.
    src = os.path.join(raw_root or RAW_ROOT, task, f"{task}.h5")
    cams = cameras_for(task, jsonl_path, include_global)
    os.makedirs(out_root, exist_ok=True)
    stats = []

    with h5py.File(src, "r") as f:
        traj_keys = sorted(f.keys(), key=traj_sort_key)
        for cam in cams:
            t0 = time.perf_counter()
            index, total, shape, dtype = {}, 0, None, None
            for tk in traj_keys:
                d = f[tk]["obs"]["sensor_data"][cam]["rgb"]
                index[tk] = [total, int(d.shape[0])]
                total += int(d.shape[0])
                shape, dtype = d.shape[1:], d.dtype

            base = os.path.join(out_root, f"{task}__{cam}")
            if codec == "raw":
                path = base + ".u8"
                mm = np.lib.format.open_memmap(
                    path + ".npy", mode="w+", dtype=dtype, shape=(total,) + tuple(shape))
                for tk in traj_keys:
                    off, n = index[tk]
                    # Sequential whole-dataset read: every gzip chunk is inflated
                    # exactly once here, versus 6.5x amplification under the
                    # random per-frame access this cache replaces.
                    mm[off:off + n] = f[tk]["obs"]["sensor_data"][cam]["rgb"][:]
                mm.flush()
                del mm
                path = path + ".npy"
            else:
                path = base + ".h5"
                kw = {"chunks": (1,) + tuple(shape)}   # one whole frame per chunk
                if codec == "gzip_frame":
                    kw.update(compression="gzip", compression_opts=5)
                elif codec == "lzf_frame":
                    kw.update(compression="lzf")
                with h5py.File(path, "w") as g:
                    d = g.create_dataset("frames", shape=(total,) + tuple(shape),
                                         dtype=dtype, **kw)
                    for tk in traj_keys:
                        off, n = index[tk]
                        d[off:off + n] = f[tk]["obs"]["sensor_data"][cam]["rgb"][:]

            with open(base + ".index.json", "w") as fh:
                json.dump({"task": task, "camera": cam, "codec": codec,
                           "frame_shape": list(shape), "dtype": str(dtype),
                           "total_frames": total, "index": index}, fh)

            secs = time.perf_counter() - t0
            size = os.path.getsize(path)
            stats.append((cam, total, size, secs))
            print(f"    {cam:<24} {total:>7,} frames  {size/2**30:>6.2f} GB  "
                  f"{secs:>6.1f}s  ({total/secs:>6.0f} frames/s)", flush=True)

            if verify_n:
                verify(f, task, cam, path, codec, index, verify_n)
    return stats


def verify(h5src, task, cam, path, codec, index, n):
    """Byte-identical check against the source. A cache that is fast and wrong
    is worse than the slow correct path, so this is not optional."""
    rs = np.random.RandomState(0)
    keys = list(index.keys())
    reader = (np.load(path, mmap_mode="r") if codec == "raw"
              else h5py.File(path, "r")["frames"])
    bad = 0
    for _ in range(n):
        tk = keys[rs.randint(len(keys))]
        off, cnt = index[tk]
        t = rs.randint(cnt)
        want = np.asarray(h5src[tk]["obs"]["sensor_data"][cam]["rgb"][t])
        got = np.asarray(reader[off + t])
        if not np.array_equal(want, got):
            bad += 1
    print(f"      verify {n} random frames: "
          f"{'OK bit-identical' if bad == 0 else f'{bad} MISMATCH'}", flush=True)
    if bad:
        raise SystemExit(f"verification failed for {task}/{cam}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=TASKS)
    ap.add_argument("--out_root", default=DEFAULT_OUT)
    ap.add_argument("--codec", default="raw",
                    choices=["raw", "gzip_frame", "lzf_frame"],
                    help="raw = uncompressed .npy memmap; *_frame = HDF5 "
                         "re-chunked to one whole frame per chunk")
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--raw_root", default=None,
                    help="Dataset root the h5 frames are read from. Unset = the "
                         "module default, i.e. current behaviour.")
    ap.add_argument("--include_global", action="store_true",
                    help="also decode the global view (never read by a DP arm)")
    ap.add_argument("--verify", type=int, default=200,
                    help="random frames per camera compared against the source")
    a = ap.parse_args()

    out = os.path.join(a.out_root, a.codec)
    print(f"=== decode cache  codec={a.codec}  out={out} ===", flush=True)
    grand_n = grand_b = grand_s = 0
    for task in a.tasks:
        print(f"  {task}", flush=True)
        for _cam, n, b, s in convert_task(task, out, a.jsonl, a.codec,
                                          a.include_global, a.verify, raw_root=a.raw_root):
            grand_n += n
            grand_b += b
            grand_s += s
    print(f"\n總計 {grand_n:,} frames  {grand_b/2**30:.1f} GB  {grand_s/60:.1f} min")


if __name__ == "__main__":
    main()
