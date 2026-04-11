"""
inference.py — OpenEnv Hackathon Inference Script
Daily Plan Synthesis Environment

REQUIRED ENV VARS (evaluator provides these):
    API_BASE_URL     — LLM proxy endpoint  (injected by validator)
    API_KEY          — LiteLLM proxy key   (injected by validator)
    MODEL_NAME       — Model id            (default: Qwen/Qwen2.5-72B-Instruct)
    ENV_SERVER_URL   — Server URL          (default: http://localhost:8000)
    IMAGE_NAME       — Docker image name   (optional)

STDOUT FORMAT (strictly followed — do not change):
    [START] task=<n> env=<benchmark> model=<model>
    [STEP]  step=<n> action=<json> reward=<0.00> done=<true|false> error=<msg|null>
    [END]   success=<true|false> steps=<n> score=<0.000> rewards=<r1,r2,...>
"""
from __future__ import annotations

# ── Self-healing dependency bootstrap ─────────────────────────────────────────
# The validator may not pre-install packages. This block ensures openai is
# available before anything else is imported. Runs in under 5 seconds if
# already installed (pip skips it). Safe to run in any environment.
import subprocess
import sys


def _ensure_deps() -> None:
    required = [
        "openai>=1.0.0",
        "httpx>=0.24.0",
        "openenv-core>=0.2.0",
    ]
    for pkg in required:
        try:
            pkg_name = pkg.split(">=")[0].replace("-", "_")
            __import__(pkg_name)
        except ImportError:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", pkg, "--quiet"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )


_ensure_deps()
# ── End bootstrap ──────────────────────────────────────────────────────────────

import asyncio
import json
import os
import textwrap
from typing import List, Optional

from openai import OpenAI

from daily_plan_env.client import DailyPlanEnv
from daily_plan_env.models import DailyPlanAction, DailyPlanObservation

# ── Configuration ──────────────────────────────────────────────────────────────
# Evaluator injects these two — use os.environ[] (hard brackets) so a missing
# var fails loudly rather than silently routing to the wrong provider.
API_BASE_URL: str = os.environ["API_BASE_URL"]
API_KEY: str = os.environ["API_KEY"]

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
You are an expert daily plan synthesis agent. Your job is to build a feasible,
constraint-aware daily plan for a user using the available tools.

Available tools (return exactly one JSON action per turn):
{"tool": "Email.list_recent", "params": {"time_window": "today", "filters": {"unread": true}}}
{"tool": "Email.get", "params": {"thread_id": "<id>"}}
{"tool": "Email.add_label", "params": {"thread_id": "<id>", "label": "CRITICAL|WORK|SOCIAL|FYI|LATER"}}
{"tool": "Email.send_reply", "params": {"thread_id": "<id>", "text": "<reply>"}}
{"tool": "Cal.list", "params": {"day": "today"}}
{"tool": "Cal.create_event", "params": {"start": "HH:MM", "end": "HH:MM", "title": "<title>", "tags": ["focus"]}}
{"tool": "Cal.move_event", "params": {"event_id": "<id>", "new_start": "HH:MM", "new_end": "HH:MM"}}
{"tool": "Tasks.list", "params": {"filter": "all|open|critical"}}
{"tool": "Tasks.create", "params": {"title": "<t>", "due": "today", "priority": "high", "origin_thread_id": null}}
{"tool": "Tasks.update", "params": {"task_id": "<id>", "fields": {"status": "done"}}}
{"tool": "Bookings.search", "params": {"kind": "room|ride|call_link", "time_window": "HH:MM-HH:MM"}}
{"tool": "Bookings.book", "params": {"option_id": "<id>"}}
{"tool": "Env.get_tool_catalog", "params": {}}
{"tool": "Env.commit_plan", "params": {}}

Strategy: list emails → label critical ones → create tasks → schedule events → commit plan.
Reply ONLY with valid JSON. No explanation. No markdown fences.
""").strip()


# ── Structured logging (exact hackathon format) ────────────────────────────────
def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    action_single = action.replace("\n", " ").replace("\r", "")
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
def obs_to_prompt(obs: DailyPlanObservation, step: int, history: List[str]) -> str:
    lines = [f"Step {step}/{MAX_STEPS} | Day load: {obs.day_load}"]
    if obs.shock_event:
        lines.append(f"\nURGENT SHOCK EVENT: {obs.shock_event}")
    if obs.last_action_result:
        lines.append(f"\nLast result: {obs.last_action_result}")
    if obs.emails:
        lines.append("\n=== INBOX ===")
        for e in obs.emails[:5]:
            labels = ",".join(e.labels) if e.labels else "none"
            lines.append(f"  [{e.thread_id}] {e.sender_role.upper()} | {e.subject} | labels={labels} | unread={e.unread}")
    if obs.calendar_events:
        lines.append("\n=== CALENDAR ===")
        for ev in obs.calendar_events[:10]:
            lines.append(f"  [{ev.event_id}] {ev.start}-{ev.end} | {ev.title} | movable={ev.movable}")
    if obs.tasks:
        lines.append("\n=== TASKS ===")
        for t in obs.tasks[:6]:
            lines.append(f"  [{t.task_id}] {t.priority.upper()} | {t.title} | due={t.due} | {t.status}")
    if history:
        lines.append("\n=== RECENT ACTIONS ===")
        for h in history[-4:]:
            lines.append(f"  {h}")
    lines.append("\nRespond with exactly one JSON action object.")
    return "\n".join(lines)[:6000]


# ── LLM action selection ───────────────────────────────────────────────────────
_FALLBACK_SEQUENCE = [
    DailyPlanAction(tool="Email.list_recent", params={"time_window": "today", "filters": {"unread": True}}),
    DailyPlanAction(tool="Cal.list", params={"day": "today"}),
    DailyPlanAction(tool="Tasks.list", params={"filter": "open"}),
    DailyPlanAction(tool="Env.commit_plan", params={}),
]


def get_model_action(client: OpenAI, obs: DailyPlanObservation, step: int, history: List[str]) -> DailyPlanAction:
    user_prompt = obs_to_prompt(obs, step, history)
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=False,
        )
        text = (completion.choices[0].message.content or "").strip()
        # Strip markdown fences if model wraps response
        if text.startswith("```"):
            text = text.strip("`")
            if text.startswith("json"):
                text = text[4:]
        data = json.loads(text.strip())
        return DailyPlanAction(**data)
    except Exception as exc:
        print(f"[DEBUG] Model parse error: {exc}", flush=True)
        return _FALLBACK_SEQUENCE[(step - 1) % len(_FALLBACK_SEQUENCE)]


# ── Entry point ────────────────────────────────────────────────────────────────
async def main() -> None:
    # Initialize OpenAI client pointed at the validator's LiteLLM proxy.
    # API_BASE_URL and API_KEY come strictly from os.environ — no fallbacks.
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    if IMAGE_NAME:
        env = await DailyPlanEnv.from_docker_image(IMAGE_NAME)
    else:
        env = DailyPlanEnv(base_url=ENV_SERVER_URL)

    history: List[str] = []
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=TASK_NAME, env=BENCHMARK, model=MODEL_NAME)

    try:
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
                    done = False
                    reward = 0.0
                    error = str(step_err)[:100]
                    obs = DailyPlanObservation(
                        last_action_result=str(step_err),
                        committed=False,
                        emails=[],
                        calendar_events=[],
                        tasks=[],
                        step=step,
                        day_load="medium",
                        booking_options=[],
                        tool_catalog=[],
                        shock_event=None,
                    )

                rewards.append(reward)
                steps_taken = step
                log_step(step=step, action=action_str, reward=reward, done=done, error=error)
                history.append(f"Step {step}: {action.tool} -> {getattr(obs, 'last_action_result', '')[:60]}")

                if done:
                    break

        max_possible = 1.0 + MAX_STEPS * 0.2
        raw_score = sum(rewards)
        score = max(0.0, min(1.0, (raw_score + 1.0) / (max_possible + 1.0)))
        success = score >= SUCCESS_SCORE_THRESHOLD

    except Exception as e:
        print(f"[DEBUG] Episode error: {e}", flush=True)
        import traceback
        traceback.print_exc(file=sys.stdout)
    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


if __name__ == "__main__":
    asyncio.run(main())