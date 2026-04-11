from __future__ import annotations

import subprocess
import sys

def _ensure_deps() -> None:
    for mod, spec in [("openai", "openai>=1.0.0"), ("httpx", "httpx>=0.24.0")]:
        try:
            __import__(mod)
        except ImportError:
            try:
                subprocess.check_call(
                    [sys.executable, "-m", "pip", "install", spec, "--quiet"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            except Exception as dep_err:
                print(f"[DEBUG] Dependency install failed for {spec}: {dep_err}", flush=True)

_ensure_deps()

import asyncio
import json
import os
import textwrap
from typing import Any, List, Optional

import httpx

try:
    from openai import OpenAI
except Exception:
    OpenAI = None
from daily_plan_env.client import DailyPlanEnv
from daily_plan_env.models import DailyPlanAction, DailyPlanObservation

API_BASE_URL: str = os.environ["API_BASE_URL"]
API_KEY: str = os.environ["API_KEY"]
HF_TOKEN = os.getenv("HF_TOKEN", "")
MODEL_NAME: str = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
IMAGE_NAME: Optional[str] = os.getenv("IMAGE_NAME") or os.getenv("LOCAL_IMAGE_NAME")
ENV_SERVER_URL: str = os.getenv("ENV_SERVER_URL", "http://localhost:8000")
TASK_NAME: str = os.getenv("DAILY_PLAN_TASK", "daily_plan_synthesis")
BENCHMARK: str = os.getenv("DAILY_PLAN_BENCHMARK", "daily_plan_env")

MAX_STEPS = 18
TEMPERATURE = 0.3
MAX_TOKENS = 400
SUCCESS_SCORE_THRESHOLD = 0.5

SYSTEM_PROMPT = textwrap.dedent("""
You are an expert daily plan synthesis agent. Build a feasible daily plan.
Reply ONLY with valid JSON. No explanation. No markdown fences.

Tools:
{"tool": "Email.list_recent", "params": {"time_window": "today", "filters": {"unread": true}}}
{"tool": "Email.get", "params": {"thread_id": "<id>"}}
{"tool": "Email.add_label", "params": {"thread_id": "<id>", "label": "CRITICAL"}}
{"tool": "Email.send_reply", "params": {"thread_id": "<id>", "text": "<reply>"}}
{"tool": "Cal.list", "params": {"day": "today"}}
{"tool": "Cal.create_event", "params": {"start": "HH:MM", "end": "HH:MM", "title": "<title>", "tags": ["focus"]}}
{"tool": "Cal.move_event", "params": {"event_id": "<id>", "new_start": "HH:MM", "new_end": "HH:MM"}}
{"tool": "Tasks.list", "params": {"filter": "open"}}
{"tool": "Tasks.create", "params": {"title": "<t>", "due": "today", "priority": "high", "origin_thread_id": null}}
{"tool": "Tasks.update", "params": {"task_id": "<id>", "fields": {"status": "done"}}}
{"tool": "Bookings.search", "params": {"kind": "room", "time_window": "10:00-12:00"}}
{"tool": "Bookings.book", "params": {"option_id": "<id>"}}
{"tool": "Env.get_tool_catalog", "params": {}}
{"tool": "Env.commit_plan", "params": {}}
""").strip()


def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    print(
        f"[STEP] step={step} action={action.replace(chr(10), ' ')} reward={reward:.2f} done={str(done).lower()} error={error if error else 'null'}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={','.join(f'{r:.2f}' for r in rewards)}",
        flush=True,
    )


def obs_to_prompt(obs: DailyPlanObservation, step: int, history: List[str]) -> str:
    lines = [f"Step {step}/{MAX_STEPS} | Day load: {obs.day_load}"]
    if obs.shock_event:
        lines.append(f"SHOCK: {obs.shock_event}")
    if obs.last_action_result:
        lines.append(f"Last result: {obs.last_action_result[:200]}")
    if obs.emails:
        lines.append("INBOX:")
        for e in obs.emails[:5]:
            lines.append(f"  [{e.thread_id}] {e.sender_role} | {e.subject}")
    if obs.tasks:
        lines.append("TASKS:")
        for t in obs.tasks[:6]:
            lines.append(f"  [{t.task_id}] {t.priority} | {t.title} | {t.status}")
    if obs.calendar_events:
        lines.append("CALENDAR:")
        for ev in obs.calendar_events[:6]:
            lines.append(f"  [{ev.event_id}] {ev.start}-{ev.end} | {ev.title}")
    if history:
        lines.append("RECENT:")
        for h in history[-3:]:
            lines.append(f"  {h}")
    lines.append("Return one JSON action.")
    return "\n".join(lines)[:4000]


_FALLBACKS = [
    DailyPlanAction(tool="Email.list_recent", params={"time_window": "today", "filters": {"unread": True}}),
    DailyPlanAction(tool="Cal.list", params={"day": "today"}),
    DailyPlanAction(tool="Tasks.list", params={"filter": "open"}),
    DailyPlanAction(tool="Env.commit_plan", params={}),
]


def get_model_action(client: Any, obs: DailyPlanObservation, step: int, history: List[str]) -> DailyPlanAction:
    try:
        if client is not None:
            completion = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": obs_to_prompt(obs, step, history)},
                ],
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
                stream=False,
            )
            text = (completion.choices[0].message.content or "").strip()
        else:
            base = API_BASE_URL.rstrip("/")
            url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
            payload = {
                "model": MODEL_NAME,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": obs_to_prompt(obs, step, history)},
                ],
                "temperature": TEMPERATURE,
                "max_tokens": MAX_TOKENS,
                "stream": False,
            }
            headers = {
                "Authorization": f"Bearer {API_KEY}",
                "Content-Type": "application/json",
            }
            with httpx.Client(timeout=20.0) as http:
                resp = http.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
            text = (data.get("choices", [{}])[0].get("message", {}).get("content") or "").strip()
        if text.startswith("```"):
            text = "\n".join(l for l in text.split("\n") if not l.strip().startswith("```")).strip()
        return DailyPlanAction(**json.loads(text))
    except Exception as exc:
        print(f"[DEBUG] LLM error: {exc}", flush=True)
        return _FALLBACKS[(step - 1) % len(_FALLBACKS)]


async def main() -> None:
    history: List[str] = []
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=TASK_NAME, env=BENCHMARK, model=MODEL_NAME)

    try:
        # Use HF_TOKEN if available; fall back to a dummy key.
        # The evaluator provides a real token. This prevents crashing if absent.
        api_key = HF_TOKEN if HF_TOKEN else "dummy-key-no-token"
        client = OpenAI(base_url=API_BASE_URL, api_key=api_key) if OpenAI else None

        if IMAGE_NAME:
            try:
                env = await DailyPlanEnv.from_docker_image(IMAGE_NAME)
            except Exception as image_err:
                print(f"[DEBUG] Docker image bootstrap failed: {image_err}", flush=True)
                env = DailyPlanEnv(base_url=ENV_SERVER_URL)
        else:
            env = DailyPlanEnv(base_url=ENV_SERVER_URL)

        async with env:
            obs, info = await env.reset()

            for step in range(1, MAX_STEPS + 1):
                if getattr(obs, "committed", False):
                    break

                action = get_model_action(client, obs, step, history)
                action_str = json.dumps(action.model_dump(), separators=(",", ":"))
                error: Optional[str] = None
                reward = 0.0
                done = False

                try:
                    obs, reward, done, info = await env.step(action)
                    if hasattr(obs, "last_action_result") and obs.last_action_result.startswith("ERROR"):
                        error = obs.last_action_result[:100]
                except Exception as step_err:
                    print(f"[DEBUG] Step error: {step_err}", flush=True)
                    error = str(step_err)[:100]
                    obs = DailyPlanObservation(
                        last_action_result=str(step_err), committed=False,
                        emails=[], calendar_events=[], tasks=[], step=step,
                        day_load="medium", booking_options=[], tool_catalog=[],
                        shock_event=None,
                    )

                rewards.append(reward)
                steps_taken = step
                log_step(step=step, action=action_str, reward=reward, done=done, error=error)
                history.append(f"Step {step}: {action.tool} -> {getattr(obs, 'last_action_result', '')[:50]}")

                if done:
                    break

        raw_score = sum(rewards)
        max_possible = 1.0 + MAX_STEPS * 0.2
        score = max(0.0, min(1.0, (raw_score + 1.0) / (max_possible + 1.0)))
        success = score >= SUCCESS_SCORE_THRESHOLD

    except Exception as e:
        print(f"[DEBUG] Episode error: {e}", flush=True)
        import traceback
        traceback.print_exc(file=sys.stdout)
    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as fatal_err:
        print(f"[DEBUG] Fatal runner error: {fatal_err}", flush=True)
        log_end(success=False, steps=0, score=0.0, rewards=[])
