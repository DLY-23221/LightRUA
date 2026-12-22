"""In-memory loopback server for tests/browser.cjs only."""
from pathlib import Path
import sys

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server

if __name__ == "__main__":
    server.HOST = "127.0.0.1:18060"
    uvicorn.run(
        server.create_app(":memory:", enable_drive=False),
        host="127.0.0.1", port=18060, access_log=False,
    )
