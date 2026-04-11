from __future__ import annotations

import asyncio
import subprocess
import time
from typing import Optional

import httpx

from daily_plan_env.models import DailyPlanAction, DailyPlanObservation, DailyPlanState


class DailyPlanEnv:
    """Client for Daily Plan Synthesis Environment."""

    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url.rstrip("/")
        self._client: Optional[httpx.AsyncClient] = None
        self._session_id: Optional[str] = None

    async def __aenter__(self):
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=30.0)
        return self

    async def __aexit__(self, *args):
        if self._client:
            await self._client.aclose()

    async def reset(self, task: str = "adaptive_replanning") -> tuple[DailyPlanObservation, dict]:
        if self._client is None:
            self._client = httpx.AsyncClient(base_url=self.base_url, timeout=30.0)
        payload = {"task": task}
        if self._session_id:
            payload["session_id"] = self._session_id
        resp = await self._client.post("/reset", json=payload)
        resp.raise_for_status()
        data = resp.json()
        self._session_id = data.get("session_id")
        return DailyPlanObservation(**data["observation"]), data.get("info", {})

    async def step(
        self, action: DailyPlanAction
    ) -> tuple[DailyPlanObservation, float, bool, dict]:
        if self._client is None:
            self._client = httpx.AsyncClient(base_url=self.base_url, timeout=30.0)
        payload = action.model_dump()
        if self._session_id:
            payload = {"session_id": self._session_id, "action": payload}
        resp = await self._client.post("/step", json=payload)
        resp.raise_for_status()
        data = resp.json()
        return (
            DailyPlanObservation(**data["observation"]),
            float(data["reward"]),
            bool(data["done"]),
            data.get("info", {}),
        )

    async def state(self) -> DailyPlanState:
        if self._client is None:
            self._client = httpx.AsyncClient(base_url=self.base_url, timeout=30.0)
        params = {"session_id": self._session_id} if self._session_id else None
        resp = await self._client.get("/state", params=params)
        resp.raise_for_status()
        return DailyPlanState(**resp.json())

    async def tasks(self) -> list[dict]:
        if self._client is None:
            self._client = httpx.AsyncClient(base_url=self.base_url, timeout=30.0)
        resp = await self._client.get("/tasks")
        resp.raise_for_status()
        return resp.json().get("tasks", [])

    async def grade(self) -> float:
        if not self._session_id:
            raise RuntimeError("No active session")
        if self._client is None:
            self._client = httpx.AsyncClient(base_url=self.base_url, timeout=30.0)
        resp = await self._client.get("/grade", params={"session_id": self._session_id})
        resp.raise_for_status()
        return float(resp.json()["score"])

    @classmethod
    async def from_docker_image(
        cls, image_name: str, port: int = 8000
    ) -> "DailyPlanEnv":
        """Spin up environment from Docker image (used by hackathon evaluator)."""
        container_name = f"daily-plan-env-{int(time.time())}"
        cmd = [
            "docker",
            "run",
            "-d",
            "--name",
            container_name,
            "-p",
            f"{port}:8000",
            image_name,
        ]
        subprocess.run(cmd, check=True, capture_output=True)

        client = cls(base_url=f"http://localhost:{port}")
        for _ in range(30):
            try:
                async with httpx.AsyncClient() as c:
                    r = await c.get(f"http://localhost:{port}/health", timeout=2)
                    if r.status_code == 200:
                        break
            except Exception:
                pass
            await asyncio.sleep(1)
        client._container_name = container_name
        return client

    async def close(self):
        if self._client:
            await self._client.aclose()
        if hasattr(self, "_container_name"):
            subprocess.run(["docker", "stop", self._container_name], capture_output=True)
            subprocess.run(["docker", "rm", self._container_name], capture_output=True)


class SyncDailyPlanEnv:
    """Compatibility sync wrapper used by legacy helper imports."""

    def __init__(self, base_url: str = "http://localhost:8000"):
        self._env = DailyPlanEnv(base_url=base_url)

    def reset(self, task: str = "adaptive_replanning"):
        return asyncio.run(self._env.reset(task=task))

    def step(self, action: DailyPlanAction):
        return asyncio.run(self._env.step(action))

    def state(self):
        return asyncio.run(self._env.state())

    def tasks(self):
        return asyncio.run(self._env.tasks())

    def grade(self):
        return asyncio.run(self._env.grade())

    def close(self):
        return asyncio.run(self._env.close())
