"""Standalone AS2-W camera reader in the existing SDK environment."""

import base64
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".as2w-deps"))
os.environ.setdefault("CYCLONEDDS_HOME", str(ROOT.parent / ".local/cyclonedds"))


def initialize(interface):
    if (Path("/sys/class/net") / interface / "operstate").read_text().strip() != "up":
        raise RuntimeError("link down")
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize

    ChannelFactoryInitialize(0, interface)


if __name__ == "__main__":
    initialize(sys.argv[1])
    from unitree_sdk2py.go2.video.video_client import VideoClient

    cam = VideoClient()
    cam.SetTimeout(1.0)
    cam.Init()
    while True:
        start = time.monotonic()
        rc, data = cam.GetImageSample()
        if rc or not data:
            raise RuntimeError("camera unavailable")
        print("FRAME", start, base64.b64encode(bytes(data)).decode(), flush=True)
        time.sleep(max(0, start + 0.1 - time.monotonic()))
