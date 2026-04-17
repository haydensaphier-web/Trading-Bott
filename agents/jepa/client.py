"""JEPA HTTP Client — thin wrapper around the inference service."""

from __future__ import annotations

import json
import urllib.request

_BASE_URL = "http://127.0.0.1:8001"
_TIMEOUT = 5  # seconds


class JEPAClient:
    def __init__(self, base_url: str = _BASE_URL, timeout: int = _TIMEOUT):
        self._base_url = base_url
        self._timeout = timeout

    def health(self) -> dict:
        with urllib.request.urlopen(f"{self._base_url}/health", timeout=self._timeout) as r:
            return json.loads(r.read())

    def rollout(
        self,
        features: list[list[float]],
        iv_rank: float,
        iv_rv_ratio: float,
        adx: float,
        di_spread: float,
    ) -> dict:
        payload = json.dumps({
            "features": features,
            "iv_rank": iv_rank,
            "iv_rv_ratio": iv_rv_ratio,
            "adx": adx,
            "di_spread": di_spread,
        }).encode()
        req = urllib.request.Request(
            f"{self._base_url}/rollout",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self._timeout) as r:
            return json.loads(r.read())
