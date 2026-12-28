"""Prove a demo dataset and a scene config describe the SAME cameras.

The failure this exists to prevent
----------------------------------
A dataset collected under one camera layout and evaluated under another fails
silently: it reads as a bad policy, not a bad config. ThreeRobotsStackCube has
two configs -- the stock layout (four pixel-identical sensors) and the v2
layout its demonstrations were collected with (one viewpoint per agent).

The check does not trust VERSION.json. It reads the camera extrinsics actually
recorded in the demo h5 and compares them against the poses the config asks for:

  position   cam2world_gl[:3, 3]   ==  the look_at eye / pose translation
  direction  -cam2world_gl[:3, 2]  ==  normalize(target - eye)   (GL: -Z forward)

The -Z convention is verified, not assumed: on LiftBarrier's known-good data the
cosine against the config's view direction is exactly -1.0000 on +Z.

    python tools/check_dataset_contract.py <dataset_root> [Task ...]

Exit 0 = every task's demos match the config eval would resolve for it.
CPU only, no simulator, ~a second.
"""
import json
import os
import sys

import h5py
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from brainpolicy import tasks as task_table  # noqa: E402

POS_TOL = 1e-4
DIR_TOL = 1e-4


def resolved_config(task):
    """The config scripts/eval.py uses for this task."""
    if task in task_table.TASKS:
        return task_table.config_path(task)
    return None


def config_cameras(cfg):
    out = {}
    for s in cfg.get("cameras", {}).get("sensor", []):
        p = s["pose"]
        if p["type"] == "look_at":
            eye = np.array(p["params"][0], float)
            tgt = np.array(p["params"][1], float)
            d = tgt - eye
            out[s["uid"]] = (eye, d / np.linalg.norm(d))
        else:                       # explicit pose: translation only
            out[s["uid"]] = (np.array(p["params"][0], float), None)
    return out


def check_task(root, task):
    h5p = os.path.join(root, task, f"{task}.h5")
    if not os.path.exists(h5p):
        return [f"{task}: no h5 at {h5p}"], 0
    cfgp = resolved_config(task)
    if cfgp is None or not os.path.exists(cfgp):
        return [f"{task}: config not resolved ({cfgp})"], 0
    cams = config_cameras(yaml.safe_load(open(cfgp)))

    errs, n = [], 0
    with h5py.File(h5p, "r") as f:
        keys = [k for k in f.keys() if k.startswith("traj_")]
        if not keys:
            return [f"{task}: {h5p} holds no trajectories"], 0
        traj = f[sorted(keys, key=lambda s: int(s.split("_")[1]))[0]]
        sp = traj["obs"]["sensor_param"]
        recorded = set(sp.keys())
        if recorded != set(cams):
            errs.append(f"{task}: camera SET differs -- h5 {sorted(recorded)} "
                        f"vs config {sorted(cams)}")
            return errs, 0
        for uid, (eye, fwd) in cams.items():
            c2w = np.array(sp[uid]["cam2world_gl"][0])
            dp = float(np.linalg.norm(c2w[:3, 3] - eye))
            if dp > POS_TOL:
                errs.append(f"{task}/{uid}: position off by {dp:.5f} m "
                            f"(h5 {np.round(c2w[:3,3],4)} vs config {eye})")
            if fwd is not None:
                dd = float(np.linalg.norm(-c2w[:3, 2] - fwd))
                if dd > DIR_TOL:
                    errs.append(f"{task}/{uid}: view direction off by {dd:.5f} "
                                f"(cos {(-c2w[:3,2])@fwd:+.5f})")
            n += 1
    if not errs:
        distinct = []
        with h5py.File(h5p, "r") as f:
            traj = f[sorted(f.keys(), key=lambda s: int(s.split("_")[1]))[0]]
            sp = traj["obs"]["sensor_param"]
            for uid in cams:
                e = np.array(sp[uid]["extrinsic_cv"][0])
                if not any(np.allclose(e, g, atol=1e-6) for g in distinct):
                    distinct.append(e)
        print(f"  {task:22s} OK  {n} cameras, {len(distinct)} distinct "
              f"viewpoint(s)  [{os.path.relpath(cfgp, ROOT)}]")
    return errs, n


def main():
    root = sys.argv[1]
    tasks = sys.argv[2:] or [d for d in sorted(os.listdir(root))
                             if os.path.isdir(os.path.join(root, d))]
    print(f"dataset root: {root}")
    vpath = os.path.join(root, "VERSION.json")
    if os.path.exists(vpath):
        doc = json.load(open(vpath))
        for t, e in sorted(doc.get("tasks", {}).items()):
            snap = e.get("object_snap")
            snap_s = {True: "ON ", False: "OFF", None: "?  "}[snap]
            print(f"  VERSION.json: {t:22s} snap={snap_s} "
                  f"n={e.get('num_demos')} src={e.get('provenance', 'collected')}")
    all_errs = []
    for t in tasks:
        errs, _ = check_task(root, t)
        all_errs += errs
    if all_errs:
        print("\nFAIL:")
        for e in all_errs:
            print("  " + e)
        sys.exit(1)
    print("\nall tasks: demo cameras match the config eval resolves")


if __name__ == "__main__":
    main()
