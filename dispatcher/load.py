"""Real-time load: EWMA of each model router's GET /load/prefill_queue."""

from __future__ import annotations

import asyncio
import logging

import httpx

from dispatcher.config import ModelEndpoint

log = logging.getLogger(__name__)


class PrefillQueueMonitor:
    def __init__(self, endpoints: dict[str, ModelEndpoint], http: httpx.AsyncClient,
                 alpha: float, interval_s: float):
        self._endpoints = endpoints
        self._http = http
        self._alpha = alpha
        self._interval_s = interval_s
        self.ewma_ms: dict[str, float | None] = {name: None for name in endpoints}

    async def poll_once(self) -> None:
        await asyncio.gather(*(self._poll(name, ep) for name, ep in self._endpoints.items()))

    async def _poll(self, name: str, ep: ModelEndpoint) -> None:
        try:
            r = await self._http.get(f"{ep.url}/load/prefill_queue", timeout=self._interval_s)
            r.raise_for_status()
            ms = float(r.json()["estimated_prefill_queue_ms"])
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as e:
            # Keep the last estimate; the router may be restarting.
            log.warning("prefill queue poll failed for %s: %s", name, e)
            return
        prev = self.ewma_ms[name]
        self.ewma_ms[name] = ms if prev is None else self._alpha * ms + (1 - self._alpha) * prev

    async def run(self) -> None:
        while True:
            await self.poll_once()
            await asyncio.sleep(self._interval_s)

    def queue_ms(self, name: str) -> float:
        """0 until the first successful sample."""
        return self.ewma_ms[name] or 0.0
