"""
Email Triage Environment — Python Client
=========================================
Provides a convenient sync/async interface for training code.
Compatible with the OpenEnv EnvClient pattern.

Usage (sync):
    from client import EmailTriageEnv
    from models import TriageAction

    with EmailTriageEnv(base_url="https://your-space.hf.space").sync() as env:
        obs = env.reset(task_id="easy")
        print(obs.current_email.subject)

        result = env.step(TriageAction(
            action_type="classify",
            urgency="critical",
            category="technical_support",
            reasoning="Database down = critical tech support issue",
        ))
        print(result.reward)

Usage (async):
    import asyncio
    from client import EmailTriageEnv
    from models import TriageAction

    async def main():
        async with EmailTriageEnv(base_url="https://your-space.hf.space") as env:
            obs = await env.reset(task_id="medium")
            result = await env.step(TriageAction(action_type="classify", ...))

    asyncio.run(main())
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, contextmanager
from typing import Optional

import httpx

from models import TriageAction, TriageObservation, TriageState


class _SyncEmailTriageEnv:
    """Synchronous wrapper around the HTTP API."""

    def __init__(self, base_url: str, timeout: float = 30.0):
        self._base_url = base_url.rstrip("/")
        self._client = httpx.Client(timeout=timeout)

    def reset(self, task_id: str = "easy") -> TriageObservation:
        resp = self._client.post(
            f"{self._base_url}/reset",
            json={"task_id": task_id},
        )
        resp.raise_for_status()
        return TriageObservation(**resp.json())

    def step(self, action: TriageAction) -> TriageObservation:
        resp = self._client.post(
            f"{self._base_url}/step",
            json=action.model_dump(exclude_none=True),
        )
        resp.raise_for_status()
        data = resp.json()
        return TriageObservation(**data["observation"])

    def state(self) -> TriageState:
        resp = self._client.get(f"{self._base_url}/state")
        resp.raise_for_status()
        return TriageState(**resp.json())

    def close(self):
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class EmailTriageEnv:
    """
    Async client for the Email Triage environment.
    Supports both sync (via .sync()) and async context managers.
    """

    def __init__(self, base_url: str, timeout: float = 30.0):
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None

    def sync(self) -> _SyncEmailTriageEnv:
        """Return a synchronous wrapper."""
        return _SyncEmailTriageEnv(self._base_url, self._timeout)

    async def __aenter__(self):
        self._client = httpx.AsyncClient(timeout=self._timeout)
        return self

    async def __aexit__(self, *args):
        if self._client:
            await self._client.aclose()

    async def reset(self, task_id: str = "easy") -> TriageObservation:
        resp = await self._client.post(
            f"{self._base_url}/reset",
            json={"task_id": task_id},
        )
        resp.raise_for_status()
        return TriageObservation(**resp.json())

    async def step(self, action: TriageAction) -> TriageObservation:
        resp = await self._client.post(
            f"{self._base_url}/step",
            json=action.model_dump(exclude_none=True),
        )
        resp.raise_for_status()
        data = resp.json()
        return TriageObservation(**data["observation"])

    async def state(self) -> TriageState:
        resp = await self._client.get(f"{self._base_url}/state")
        resp.raise_for_status()
        return TriageState(**resp.json())