"""Loaded console revision. Fingerprint source only, never runtime data or secrets."""

from hashlib import sha256
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent


def fingerprint():
    digest = sha256()
    for path in sorted(ROOT.glob("*.py")):
        digest.update(path.name.encode() + b"\0")
        digest.update(sha256(path.read_bytes()).digest())
    return "4.0." + digest.hexdigest()[:10]


LOADED = fingerprint()
_next_check = 0
_stale = False


def outdated():
    """Called from the HTTP layer, never from a control tick."""
    global _next_check, _stale
    if time.monotonic() >= _next_check:
        try:
            _stale = fingerprint() != LOADED
        except OSError:
            _stale = True
        _next_check = time.monotonic() + 15
    return _stale
