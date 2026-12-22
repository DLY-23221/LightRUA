"""DashScope settings for the standalone distribution. No local credential files."""

import os
import re


class ProviderError(RuntimeError):
    pass


def _host():
    workspace = os.getenv("DASHSCOPE_WORKSPACE", "").strip()
    if not workspace:
        return "dashscope.aliyuncs.com"
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", workspace):
        raise ProviderError("Invalid DashScope workspace ID")
    return workspace + ".cn-beijing.maas.aliyuncs.com"


def _key():
    value = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not value or not value.isascii() or not value.isprintable() or " " in value:
        raise ProviderError("Set DASHSCOPE_API_KEY in the server environment")
    return value
