"""Resume only the public LoTIS checkpoint. No tokens or gated model requests."""

import fcntl
import hashlib
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from urllib.request import Request, urlopen

from replay_route import MODEL, SHA

URL = "https://huggingface.co/fnnBsch/lotis/resolve/main/final_model.pth"
SIZE = 118422240
CHUNK = 4000000


def transfer(path, start, end, total):
    offset = path.stat().st_size if path.exists() else 0
    if offset == end - start:
        return
    if offset > end - start:
        raise ValueError("分片异常，请检查下载目录")
    first = start + offset
    req = Request(
        URL,
        headers={"Range": f"bytes={first}-{end - 1}", "Accept-Encoding": "identity"},
    )
    with urlopen(req, timeout=45) as response:
        if (
            response.status != 206
            or response.headers.get("Content-Range")
            != f"bytes {first}-{end - 1}/{total}"
        ):
            raise OSError("服务器未返回请求的字节范围")
        with path.open("ab", buffering=0) as out:
            left = end - first
            while left:
                block = response.read(min(left, 32768))
                if not block:
                    raise OSError("传输中断")
                left -= out.write(block)


def fetch(index):
    path = MODEL / "parts" / str(index)
    start = index * CHUNK
    for retry in range(6):
        try:
            transfer(path, start, min(SIZE, start + CHUNK), SIZE)
            return path
        except (OSError, HTTPException) as exc:
            print("分片", index, type(exc).__name__, flush=True)
            if retry == 5:
                raise SystemExit("下载未完成，重跑可续传") from None
            time.sleep(2**retry)


def main():
    (MODEL / "parts").mkdir(parents=True, exist_ok=True)
    with (MODEL / "fetch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        file = MODEL / "final_model.pth"
        if file.exists():
            if hashlib.sha256(file.read_bytes()).hexdigest() != SHA:
                raise SystemExit("已有文件校验未通过，未覆盖")
            print("LoTIS 已通过校验")
            return
        with ThreadPoolExecutor(6) as pool:
            parts = list(pool.map(fetch, range((SIZE + CHUNK - 1) // CHUNK)))
        temp = MODEL / "complete.part"
        with temp.open("wb") as dst:
            for part in parts:
                with part.open("rb") as src:
                    shutil.copyfileobj(src, dst)
        if hashlib.sha256(temp.read_bytes()).hexdigest() != SHA:
            raise SystemExit("LoTIS 校验失败，未启用")
        temp.replace(file)
        print("LoTIS 已通过校验", SHA)


if __name__ == "__main__":
    main()
