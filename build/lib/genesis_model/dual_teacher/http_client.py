from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


class ProviderError(RuntimeError):
    def __init__(self, provider: str, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code


@dataclass
class HTTPResult:
    data: dict[str, Any]
    latency_ms: int
    request_id: str | None = None


class JSONHTTPClient:
    MAX_RESPONSE_BYTES = 12_000_000

    def __init__(
        self,
        provider: str,
        base_url: str,
        api_key_env: str,
        headers: dict[str, str],
        timeout: float = 45.0,
    ):
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.provider = provider
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.headers = dict(headers)
        self.timeout = timeout

    def _key(self) -> str:
        key = os.getenv(self.api_key_env, "").strip()
        if not key:
            raise ProviderError(self.provider, f"Missing environment variable {self.api_key_env}")
        return key

    def request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> HTTPResult:
        if not path.startswith("/") or "\r" in path or "\n" in path:
            raise ValueError("path must be a safe absolute API path")
        key = self._key()
        headers = dict(self.headers)
        if self.provider == "anthropic":
            headers["x-api-key"] = key
            headers.pop("Authorization", None)
        else:
            headers["Authorization"] = f"Bearer {key}"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        if body is not None:
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            self.base_url + path,
            data=body,
            headers=headers,
            method=method.upper(),
        )
        start = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read(self.MAX_RESPONSE_BYTES + 1)
                if len(raw) > self.MAX_RESPONSE_BYTES:
                    raise ProviderError(self.provider, "Provider response exceeded the configured size limit")
                data = json.loads(raw.decode("utf-8")) if raw else {}
                if not isinstance(data, dict):
                    raise ProviderError(self.provider, "Unexpected non-object JSON response")
                return HTTPResult(
                    data=data,
                    latency_ms=round((time.monotonic() - start) * 1000),
                    request_id=response.headers.get("request-id") or response.headers.get("x-request-id"),
                )
        except urllib.error.HTTPError as exc:
            detail = exc.read(4000).decode("utf-8", "replace")
            if key:
                detail = detail.replace(key, "[REDACTED]")
            raise ProviderError(
                self.provider,
                f"HTTP {exc.code}: {detail[:1200]}",
                status_code=exc.code,
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderError(
                self.provider,
                f"Connection/response error: {type(exc).__name__}: {exc}",
            ) from exc
