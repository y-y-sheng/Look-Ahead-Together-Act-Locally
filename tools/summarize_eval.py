"""Print per-task success rates and the six-task mean from run/06_eval.sh output."""

import json
import os
import sys

TASKS = ["LiftBarrier", "PlaceFood", "TakePhoto", "ThreeRobotsStackCube",
         "TwoRobotsStackCube", "CameraAlignment"]


def main(out_dir):
    rates = []
    for task in TASKS:
        path = os.path.join(out_dir, f"{task}.json")
        if not os.path.isfile(path):
            print(f"  {task:22s} missing ({path})")
            continue
        with open(path) as handle:
            result = json.load(handle)
        rate = 100.0 * result["successes"] / result["episodes"]
        rates.append(rate)
        print(f"  {task:22s} {result['successes']:3d}/{result['episodes']:3d}  {rate:5.1f}%")
    if len(rates) == len(TASKS):
        print(f"  {'mean':22s}          {sum(rates) / len(rates):5.1f}%")
    else:
        print("  incomplete: no six-task mean")


if __name__ == "__main__":
    main(sys.argv[1])
