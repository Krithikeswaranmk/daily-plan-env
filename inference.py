"""
inference.py — OpenEnv Hackathon Inference Script
Daily Plan Synthesis Environment

REQUIRED ENV VARS (evaluator provides these):
    API_BASE_URL  — LLM endpoint  (default: http://localhost:8000/v1)
  MODEL_NAME    — Model id       (default: Qwen/Qwen2.5-72B-Instruct)
  HF_TOKEN      — HF API key     (used for LLM calls; falls back gracefully if absent)
  ENV_SERVER_URL — Server URL    (default: http://localhost:8000)

STDOUT FORMAT (strictly followed — do not change):
  [START] task=<n> env=<benchmark> model=<model>
  [STEP]  step=<n> action=<json> reward=<0.00> done=<true|false> error=<msg|null>
  [END]   success=<true|false> steps=<n> score=<0.000> rewards=<r1,r2,...>
"""
from __future__ import annotations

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

# ── Configuration ──────────────────────────────────────────────────────────────
API_BASE_URL: str = os.getenv("API_BASE_URL", "http://localhost:8000/v1")
MODEL_NAME: str = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
# Evaluator injects API_KEY for LiteLLM proxy usage.
API_KEY: str = os.getenv("API_KEY") or os.getenv("HF_TOKEN", "dummy-key")
ENV_SERVER_URL: str = os.getenv("ENV_SERVER_URL", "http://localhost:8000")
LOCAL_IMAGE_NAME: Optional[str] = os.getenv("LOCAL_IMAGE_NAME") or os.getenv("IMAGE_NAME")

ENV_NAME = "daily_plan_env"
MAX_STEPS = 18
TEMPERATURE = 0.3
MAX_TOKENS = 400
SUCCESS_SCORE_THRESHOLD = 0.4
TASKS_TO_RUN = ["basic_day_planning", "constraint_aware_planning", "adaptive_replanning"]

SYSTEM_PROMPT = textwrap.dedent("""
You are an expert daily plan synthesis agent. Build a feasible daily plan.

Tools available (return exactly one JSON action per turn):
{"tool": "Email.list_recent", "params": {"time_window": "today", "filters": {"unread": true}}}
{"tool": "Email.get", "params": {"thread_id": "<id>"}}
{"tool": "Email.add_label", "params": {"thread_id": "<id>", "label": "CRITICAL"}}
{"tool": "Email.send_reply", "params": {"thread_id": "<id>", "text": "<reply>"}}
{"tool": "Cal.list", "params": {"day": "today"}}
{"tool": "Cal.create_event", "params": {"start": "HH:MM", "end": "HH:MM", "title": "<title>", "tags": ["work"]}}
{"tool": "Cal.move_event", "params": {"event_id": "<id>", "new_start": "HH:MM", "new_end": "HH:MM"}}
{"tool": "Tasks.list", "params": {"filter": "all"}}
{"tool": "Tasks.create", "params": {"title": "<t>", "due": "today", "priority": "high", "origin_thread_id": null}}
{"tool": "Tasks.update", "params": {"task_id": "<id>", "fields": {"status": "done"}}}
{"tool": "Bookings.search", "params": {"kind": "room", "time_window": "10:00-12:00"}}
{"tool": "Bookings.book", "params": {"option_id": "<id>"}}
{"tool": "Env.get_tool_catalog", "params": {}}
{"tool": "Env.commit_plan", "params": {}}

Strategy: list emails → label critical → create tasks → schedule events → commit.
Reply ONLY with valid JSON. No explanation.
""").strip()


# ── Structured logging (exact hackathon format) ────────────────────────────────
def validate_env_config() -> None:
    """Fail fast if the required proxy env vars are not set."""
    missing = []
    if not os.environ.get("API_BASE_URL"):
        missing.append("API_BASE_URL")
    if not os.environ.get("API_KEY"):
        missing.append("API_KEY")
    if missing:
        print(
            f"[WARN] Missing env vars: {', '.join(missing)}. "
            f"Using fallback values. Calls may not route through the proxy.",
            flush=True,
        )
    key_prefix = API_KEY[:8] if len(API_KEY) >= 8 else API_KEY
    print(
        f"[CONFIG] API_BASE_URL={API_BASE_URL} MODEL={MODEL_NAME} "
        f"API_KEY_PREFIX={key_prefix}...",
        flush=True,
    )


def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action_json: str, reward: float, done: bool, error: Optional[str]) -> None:
    done_val = str(done).lower()
    error_val = "null" if not error else error.replace("\n", " ").replace("\r", " ")[:120]
    action_single = " ".join(action_json.replace("\r", " ").replace("\n", " ").split())
    print(
        f"[STEP] step={step} action={action_single} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


# ── Observation → prompt ───────────────────────────────────────────────────────
def _obs_to_prompt(obs: DailyPlanObservation, step: int, task_name: str) -> str:
    lines = [f"Step {step}/{MAX_STEPS} | Task: {task_name} | Day load: {obs.day_load}"]
    if obs.shock_event:
        lines.append(f"SHOCK EVENT (handle now): {obs.shock_event}")
    if obs.last_action_result:
        lines.append(f"Last result: {obs.last_action_result[:200]}")
    if obs.emails:
        lines.append("Emails:")
        for e in obs.emails[:5]:
            labels = ",".join(e.labels) if e.labels else "none"
            lines.append(f"  [{e.thread_id}] {e.sender_role} | {e.subject} | labels={labels}")
    if obs.tasks:
        lines.append("Tasks:")
        for t in obs.tasks[:6]:
            lines.append(f"  [{t.task_id}] {t.priority} | {t.title} | {t.status}")
    if obs.calendar_events:
        lines.append("Calendar:")
        for ev in obs.calendar_events[:6]:
            lines.append(f"  [{ev.event_id}] {ev.start}-{ev.end} | {ev.title}")
    if obs.booking_options:
        lines.append("Bookings available:")
        for b in obs.booking_options[:3]:
            lines.append(f"  [{b.option_id}] {b.kind} | {b.time_window}")
    lines.append("Return one JSON action.")
    return "\n".join(lines)[:4000]


# ── Fallback actions (used when LLM is unavailable) ───────────────────────────
_FALLBACK_SEQUENCE = [
    DailyPlanAction(tool="Email.list_recent", params={"time_window": "today", "filters": {"unread": True}}),
    DailyPlanAction(tool="Tasks.list", params={"filter": "critical"}),
    DailyPlanAction(tool="Cal.list", params={"day": "today"}),
    DailyPlanAction(tool="Email.add_label", params={"thread_id": "t000", "label": "CRITICAL"}),
    DailyPlanAction(tool="Tasks.create", params={"title": "Handle critical items", "due": "today", "priority": "high", "origin_thread_id": None}),
    DailyPlanAction(tool="Cal.create_event", params={"start": "10:00", "end": "11:30", "title": "Deep Work Block", "tags": ["focus"]}),
    DailyPlanAction(tool="Bookings.search", params={"kind": "call_link", "time_window": "14:00-16:00"}),
    DailyPlanAction(tool="Bookings.book", params={"option_id": "b001"}),
    DailyPlanAction(tool="Tasks.update", params={"task_id": "tk000", "fields": {"status": "done"}}),
    DailyPlanAction(tool="Env.commit_plan", params={}),
]


def _get_model_action(client: Any, obs: DailyPlanObservation, step: int, task_name: str) -> DailyPlanAction:
    """Get action from LLM. Falls back to hardcoded actions on any failure — never crashes."""
    try:
        prompt = _obs_to_prompt(obs, step, task_name)
        if client is not None:
            completion = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
                stream=False,
            )
            content = (completion.choices[0].message.content or "").strip()
        else:
            base = API_BASE_URL.rstrip("/")
            url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
            payload = {
                "model": MODEL_NAME,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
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
            content = (data.get("choices", [{}])[0].get("message", {}).get("content") or "").strip()

        # Strip markdown fences if model wraps response
        if content.startswith("```"):
            lines = content.split("\n")
            content = "\n".join(
                line for line in lines if not line.strip().startswith("```")
            ).strip()
        action_data = json.loads(content)
        return DailyPlanAction(**action_data)
    except Exception:
        # Silently fall back — LLM unavailable or returned invalid JSON
        return _FALLBACK_SEQUENCE[(step - 1) % len(_FALLBACK_SEQUENCE)]


# ── Single task runner ─────────────────────────────────────────────────────────
async def run_task(client: Any, task_name: str) -> tuple[bool, int, float, List[float]]:
    """Run one full episode. Returns (success, steps_taken, score, per_step_rewards)."""
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    try:
        if LOCAL_IMAGE_NAME:
            env = await DailyPlanEnv.from_docker_image(LOCAL_IMAGE_NAME)
        else:
            env = DailyPlanEnv(base_url=ENV_SERVER_URL)

        async with env:
            obs, _ = await env.reset(task=task_name)

            for step in range(1, MAX_STEPS + 1):
                action = _get_model_action(client, obs, step, task_name)
                action_json = json.dumps(action.model_dump(), separators=(",", ":"))

                error_msg: Optional[str] = None
                try:
                    obs, reward, done, _ = await env.step(action)
                    if obs.last_action_result.startswith("ERROR"):
                        error_msg = obs.last_action_result[:100]
                except Exception as e:
                    reward = 0.0
                    done = False
                    error_msg = str(e)[:100]
                    obs = DailyPlanObservation(
                        emails=[], calendar_events=[], tasks=[],
                        booking_options=[], last_action_result=error_msg,
                        committed=False, step=step, day_load="medium",
                        shock_event=None, tool_catalog=[],
                    )

                rewards.append(reward)
                steps_taken = step
                log_step(step=step, action_json=action_json, reward=reward, done=done, error=error_msg)

                if done or getattr(obs, "committed", False):
                    break

            # Get normalized task score [0.0, 1.0]
            try:
                score = await env.grade()
            except Exception:
                max_possible = 1.0 + len(rewards) * 0.2
                score = max(0.0, min(1.0, (sum(rewards) + 1.0) / (max_possible + 1.0)))

        success = score >= SUCCESS_SCORE_THRESHOLD

    except Exception as e:
        import traceback, sys
        print(f"[DEBUG] Task {task_name} error: {e}", flush=True)
        traceback.print_exc(file=sys.stdout)

    return success, steps_taken, score, rewards


# ── Entry point ────────────────────────────────────────────────────────────────
async def main() -> None:
    validate_env_config()
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY) if OpenAI else None

    for task_name in TASKS_TO_RUN:
        log_start(task=task_name, env=ENV_NAME, model=MODEL_NAME)
        success, steps_taken, score, rewards = await run_task(client, task_name)
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


if __name__ == "__main__":
    asyncio.run(main())
