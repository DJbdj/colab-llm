"""Poll the decision web API and claim the next saved evaluation request."""

from __future__ import annotations

import json
import time
import urllib.request
from typing import Callable, Optional


def _api_request(base_url: str, api_key: str, path: str, method: str = "GET") -> dict:
    request = urllib.request.Request(
        base_url.rstrip("/") + path,
        headers={"Authorization": f"Bearer {api_key}"},
        method=method,
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        result = json.loads(response.read().decode("utf-8"))
    if not isinstance(result, dict):
        raise RuntimeError(f"Invalid response from web API: {path}")
    return result


def wait_for_request(
    base_url: str,
    api_key: str,
    server_is_alive: Optional[Callable[[], bool]] = None,
    poll_interval: float = 5,
) -> str:
    """Wait for a saved web request, claim it, and return its question YAML."""
    while True:
        if server_is_alive is not None and not server_is_alive():
            raise RuntimeError("Decision settings web service exited")

        status = _api_request(base_url, api_key, "/api/status")
        if status.get("state") == "requested":
            question_settings = status.get("question_settings")
            if not isinstance(question_settings, str) or not question_settings:
                raise RuntimeError("网页提交的评估请求缺少问题/权重配置")
            _api_request(base_url, api_key, "/api/run/start", method="POST")
            return question_settings
        if status.get("state") == "error":
            raise RuntimeError("视频评估失败：" + str(status.get("error")))
        time.sleep(poll_interval)
