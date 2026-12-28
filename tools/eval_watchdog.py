"""Run a command with its output in --log; kill it if the log stays silent for --idle-timeout seconds.

Used by run/06_eval.sh: on some machines SAPIEN hangs while creating the
environment (no crash, no output). Exit code 124 marks such a kill; retrying,
ideally on another GPU or machine, usually succeeds.
"""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--idle-timeout", type=float, default=0)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("missing eval command")
    path = Path(args.log)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        changed = time.monotonic()
        size = 0
        try:
            while process.poll() is None:
                current = path.stat().st_size
                if current != size:
                    size = current
                    changed = time.monotonic()
                if args.idle_timeout > 0 and time.monotonic() - changed > args.idle_timeout:
                    log.write(f"\nERROR: eval log idle for {args.idle_timeout:g}s; stopping process group.\n")
                    log.flush()
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    return 124
                time.sleep(0.2)
            return process.returncode
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


if __name__ == "__main__":
    raise SystemExit(main())
