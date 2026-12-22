"""Independent AS2-W command watchdog. No autonomous recovery on SDK errors."""

import json
import math
import os
import select
import sys
import time

# Maximum interval between issued commands, independent of frame age and IPC lag.
COMMAND_TIMEOUT_S = 0.65


def checked_velocity(speed):
    x, y, w = speed
    if not all(math.isfinite(k) for k in speed):
        raise ValueError("invalid velocity")
    return [x, y, w]


class Watchdog:
    def __init__(self, sport):
        self.sport = sport
        self.until = None

    def stop(self):
        if self.until is not None:
            rc = self.sport.StopMove()
            if rc != 0:
                # Only a stop is idempotent. Never replay a velocity on timeout.
                retry = self.sport.StopMove()
                if retry != 0:
                    raise RuntimeError(f"StopMove failed rc={rc}, retry={retry}")
            self.until = None

    def expire(self, now):
        if self.until is not None and now >= self.until:
            self.stop()

    def apply(self, stamp, speed, now, deadline=None):
        self.expire(now)
        if (
            not 0 <= now - stamp < 0.2
            or not any(speed)
            or (deadline is not None and not now < deadline)
        ):
            self.stop()
            return
        self.until = min(
            stamp + COMMAND_TIMEOUT_S, deadline if deadline is not None else math.inf
        )
        rc = self.sport.Move(*checked_velocity(speed))
        if rc != 0:
            try:
                self.stop()
            except RuntimeError as error:
                raise RuntimeError(f"Move failed rc={rc}, {error}") from error
            raise RuntimeError(f"Move failed rc={rc}")


def main():
    from camera_bridge import initialize

    initialize(sys.argv[1])
    from unitree_sdk2py.as2.sport.sport_client import SportClient

    sport = SportClient()
    sport.SetTimeout(0.25)
    sport.Init()
    guard = Watchdog(sport)
    print("READY", flush=True)
    buf = b""
    try:
        while True:
            guard.expire(time.monotonic())
            wait = (
                0.04 if guard.until is None else max(0, guard.until - time.monotonic())
            )
            if not select.select([0], [], [], min(wait, 0.04))[0]:
                continue
            data = os.read(0, 4096)
            if not data:
                break
            buf += data
            *lines, buf = buf.split(b"\n")
            for line in lines:
                stamp, speed, deadline = json.loads(line)
                guard.apply(stamp, speed, time.monotonic(), deadline)
                print("ACK", stamp, flush=True)
    except RuntimeError as error:
        print("FAULT", str(error)[:100], flush=True)
        raise
    finally:
        guard.stop()


if __name__ == "__main__":
    main()
