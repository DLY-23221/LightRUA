"""One-shot Chromium test against a loopback-only memory database."""
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time

import uvicorn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import server  # noqa: E402


def main():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        server.HOST = f"127.0.0.1:{listener.getsockname()[1]}"
        service = uvicorn.Server(
            uvicorn.Config(server.create_app(":memory:"), log_level="error")
        )
        thread = threading.Thread(target=service.run, kwargs={"sockets": [listener]})
        thread.start()
        try:
            deadline = time.monotonic() + 20
            while not service.started:
                if not thread.is_alive() or time.monotonic() >= deadline:
                    raise RuntimeError("Preview failed to start")
                time.sleep(0.05)
            env = dict(os.environ, LIGHTRUA_PREVIEW_HOST=server.HOST)
            subprocess.run(
                ["node", "tests/browser.cjs"], cwd=ROOT, env=env, check=True, timeout=115
            )
        finally:
            service.should_exit = True
            thread.join(timeout=10)


if __name__ == "__main__":
    main()
