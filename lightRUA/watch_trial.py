"""Passive commissioning recorder. No command channel."""

import json
import select
import subprocess
import time

from odometry import Track
from streams import HERE, INTERFACE, SDK, terminate


def monitor():
    tr = Track(HERE / ".runtime" / "trials")
    proc = subprocess.Popen(
        [SDK, "-B", HERE / "odometry.py", INTERFACE],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
    )
    start = time.monotonic()
    try:
        while time.monotonic() - start < 185:
            if not select.select([proc.stdout], [], [], 1)[0]:
                raise RuntimeError("no state")
            line = proc.stdout.readline()
            if not line:
                break
            if not line.startswith(b"SPORT "):
                continue
            tr.add(json.loads(line[6:]))
            now = time.monotonic()
            if tr.phase == "idle" and tr.view(now)["still"]:
                tr.begin(now)
                print("READY", tr.record["id"], flush=True)
            if tr.phase in ("failed", "stopped"):
                print(tr.view(now), flush=True)
                return
    finally:
        tr.abort("结束记录")
        terminate(proc)


if __name__ == "__main__":
    monitor()
