"""Shared JSON HTTP client for the Token Trail example notebooks."""

import json
import os
import urllib.error
import urllib.request


def post(path, payload, *, base_url=None, timeout=120):
    """POST JSON and return decoded JSON, raising an error on request failure."""
    base_url = base_url or os.environ.get("TOKEN_TRAIL_URL", "http://127.0.0.1:8080")
    url = base_url.rstrip("/") + "/" + path.lstrip("/")
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        with error:
            detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {error.code} from {url}: {detail}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(
            f"Cannot reach {url}: {error.reason}. Check that the inference server is running."
        ) from error
