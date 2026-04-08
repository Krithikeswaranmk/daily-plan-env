"""
DailyPlanEnv client - standalone, no openenv-core dependency.
Works with Python 3.10, 3.11, 3.12, 3.13 on Windows/Linux/Mac.
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import httpx

try:
	from .models import DailyPlanAction, DailyPlanObservation, DailyPlanState
except ImportError:
	from models import DailyPlanAction, DailyPlanObservation, DailyPlanState


class DailyPlanEnv:
	"""
	Async client for the Daily Plan Synthesis environment.

	Usage (async):
		async with DailyPlanEnv(base_url="http://localhost:8000") as env:
			obs, info = await env.reset()
			obs, reward, done, info = await env.step(DailyPlanAction(tool="Cal.list", params={}))

	Usage (sync):
		with DailyPlanEnv(base_url="http://localhost:8000").sync() as env:
			obs, info = env.reset()

	Usage (from Docker):
		env = await DailyPlanEnv.from_docker_image("daily-plan-env:latest")
		async with env:
			obs, info = await env.reset()
	"""

	def __init__(self, base_url: str = "http://localhost:8000"):
		self.base_url = base_url.rstrip("/")
		self._session_id: Optional[str] = None
		self._client: Optional[httpx.AsyncClient] = None
		self._container_id: Optional[str] = None

	async def __aenter__(self) -> "DailyPlanEnv":
		self._client = httpx.AsyncClient(base_url=self.base_url, timeout=30.0)
		return self

	async def __aexit__(self, *args) -> None:
		await self.close()
		if self._client:
			await self._client.aclose()
			self._client = None

	@classmethod
	async def from_docker_image(cls, image_name: str, port: int = 8000) -> "DailyPlanEnv":
		"""Start a Docker container and return a connected client."""
		result = subprocess.run(
			["docker", "run", "-d", "-p", f"{port}:8000", image_name],
			capture_output=True,
			text=True,
		)
		if result.returncode != 0:
			raise RuntimeError(f"Docker run failed: {result.stderr}")
		container_id = result.stdout.strip()

		env = cls(base_url=f"http://localhost:{port}")
		env._container_id = container_id
		env._client = httpx.AsyncClient(base_url=env.base_url, timeout=30.0)

		# Poll health endpoint until ready (max 30s)
		for _ in range(60):
			try:
				resp = await env._client.get("/health")
				if resp.status_code == 200:
					return env
			except Exception:
				pass
			await asyncio.sleep(0.5)

		raise RuntimeError(f"Container {container_id} did not become healthy within 30 seconds")

	async def reset(self, task: Optional[str] = None) -> Tuple[DailyPlanObservation, Dict[str, Any]]:
		"""Reset the environment and return (observation, info)."""
		if self._client is None:
			self._client = httpx.AsyncClient(base_url=self.base_url, timeout=30.0)

		payload = {}
		if self._session_id:
			payload["session_id"] = self._session_id
		if task:
			payload["task"] = task

		resp = await self._client.post("/reset", json=payload)
		resp.raise_for_status()
		data = resp.json()

		self._session_id = data["session_id"]
		obs = DailyPlanObservation(**data["observation"])
		info = data.get("info", {})
		return obs, info

	async def tasks(self) -> Dict[str, Any]:
		"""Get available benchmark tasks and default task."""
		if self._client is None:
			self._client = httpx.AsyncClient(base_url=self.base_url, timeout=30.0)
		resp = await self._client.get("/tasks")
		resp.raise_for_status()
		return resp.json()

	async def grade(self) -> Dict[str, Any]:
		"""Get current episode grade for this session."""
		if not self._session_id:
			raise RuntimeError("Call reset() first")
		if self._client is None:
			raise RuntimeError("Client not initialized. Use 'async with' or call reset() first.")
		resp = await self._client.get("/grade", params={"session_id": self._session_id})
		resp.raise_for_status()
		return resp.json()

	async def step(
		self, action: DailyPlanAction
	) -> Tuple[DailyPlanObservation, float, bool, Dict[str, Any]]:
		"""Take one step. Returns (observation, reward, done, info)."""
		if not self._session_id:
			raise RuntimeError("Call reset() before step()")
		if self._client is None:
			raise RuntimeError("Client not initialized. Use 'async with' or call reset() first.")

		resp = await self._client.post(
			"/step",
			json={
				"session_id": self._session_id,
				"action": action.model_dump(),
			},
		)
		resp.raise_for_status()
		data = resp.json()

		if "error" in data:
			raise RuntimeError(data["error"])

		obs = DailyPlanObservation(**data["observation"])
		reward = float(data.get("reward", 0.0))
		done = bool(data.get("done", False))
		info = data.get("info", {})
		return obs, reward, done, info

	async def state(self) -> DailyPlanState:
		"""Get full hidden state (debug only)."""
		if not self._session_id:
			raise RuntimeError("Call reset() first")
		resp = await self._client.get("/state", params={"session_id": self._session_id})
		resp.raise_for_status()
		return DailyPlanState(**resp.json())

	async def close(self) -> None:
		"""Close the session and optionally stop Docker container."""
		if self._session_id and self._client:
			try:
				await self._client.post("/close", json={"session_id": self._session_id})
			except Exception:
				pass
			self._session_id = None

		if self._container_id:
			try:
				subprocess.run(
					["docker", "stop", self._container_id],
					capture_output=True,
					timeout=10,
				)
				subprocess.run(
					["docker", "rm", self._container_id],
					capture_output=True,
					timeout=10,
				)
			except Exception:
				pass
			self._container_id = None

	def sync(self) -> "SyncDailyPlanEnv":
		"""Return a synchronous wrapper."""
		return SyncDailyPlanEnv(self)


class SyncDailyPlanEnv:
	"""
	Synchronous wrapper around DailyPlanEnv.
	Uses asyncio.run() which is safe on Python 3.13.
	"""

	def __init__(self, env: DailyPlanEnv):
		self._env = env
		self._entered = False

	def __enter__(self) -> "SyncDailyPlanEnv":
		asyncio.run(self._env.__aenter__())
		self._entered = True
		return self

	def __exit__(self, *args) -> None:
		if self._entered:
			asyncio.run(self._env.__aexit__(*args))
			self._entered = False

	def reset(self, task: Optional[str] = None) -> Tuple[DailyPlanObservation, Dict]:
		return asyncio.run(self._env.reset(task=task))

	def step(self, action: DailyPlanAction) -> Tuple[DailyPlanObservation, float, bool, Dict]:
		return asyncio.run(self._env.step(action))

	def state(self) -> DailyPlanState:
		return asyncio.run(self._env.state())

	def tasks(self) -> Dict[str, Any]:
		return asyncio.run(self._env.tasks())

	def grade(self) -> Dict[str, Any]:
		return asyncio.run(self._env.grade())

	def close(self) -> None:
		asyncio.run(self._env.close())


# Aliases for my_env_v4 compatibility shim
MyEnvV4Env = DailyPlanEnv
MyEnvV4Action = DailyPlanAction
