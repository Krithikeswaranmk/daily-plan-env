from __future__ import annotations
import asyncio
import json
import os
import sys
import textwrap
from typing import List, Optional

# Add project root to path so daily_plan_env package is found
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from openai import OpenAI
from daily_plan_env.client import DailyPlanEnv
from daily_plan_env.models import DailyPlanAction

IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME") or os.getenv("IMAGE_NAME")
API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY", "dummy-key")
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
TASK_NAME = os.getenv("DAILY_PLAN_TASK", "daily_plan_synthesis")
BENCHMARK = os.getenv("DAILY_PLAN_BENCHMARK", "daily_plan_env")
MAX_STEPS = 18
TEMPERATURE = 0.3
MAX_TOKENS = 400
SUCCESS_SCORE_THRESHOLD = 0.5
TASKS = [
    "basic_day_planning",
    "constraint_aware_planning",
    "adaptive_replanning",
]

SYSTEM_PROMPT = textwrap.dedent(
    """
You are an expert daily plan synthesis agent. Your job is to build a feasible, constraint-aware daily plan for a user using the available tools.

Available tools and their JSON format:
- Email.list_recent: {"tool": "Email.list_recent", "params": {"time_window": "today", "filters": {"unread": true}}}
- Email.get: {"tool": "Email.get", "params": {"thread_id": "<id>"}}
- Email.add_label: {"tool": "Email.add_label", "params": {"thread_id": "<id>", "label": "CRITICAL|WORK|SOCIAL|FYI|LATER"}}
- Email.send_reply: {"tool": "Email.send_reply", "params": {"thread_id": "<id>", "text": "<reply>"}}
- Cal.list: {"tool": "Cal.list", "params": {"day": "today"}}
- Cal.create_event: {"tool": "Cal.create_event", "params": {"start": "HH:MM", "end": "HH:MM", "title": "<title>", "tags": ["focus"|"external"|"work"]}}
- Cal.move_event: {"tool": "Cal.move_event", "params": {"event_id": "<id>", "new_start": "HH:MM", "new_end": "HH:MM"}}
- Tasks.list: {"tool": "Tasks.list", "params": {"filter": "all|open|critical"}}
- Tasks.create: {"tool": "Tasks.create", "params": {"title": "<title>", "due": "today|tomorrow", "priority": "low|med|high|critical", "origin_thread_id": null}}
- Tasks.update: {"tool": "Tasks.update", "params": {"task_id": "<id>", "fields": {"status": "open|in_progress|done"}}}
- Bookings.search: {"tool": "Bookings.search", "params": {"kind": "room|ride|call_link", "time_window": "HH:MM-HH:MM"}}
- Bookings.book: {"tool": "Bookings.book", "params": {"option_id": "<id>"}}
- Env.get_tool_catalog: {"tool": "Env.get_tool_catalog", "params": {}}
- Env.commit_plan: {"tool": "Env.commit_plan", "params": {}}

RULES:
- Reply ONLY with a valid JSON action object, nothing else
- Commit within 18 steps
"""
).strip()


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


def obs_to_prompt(obs, step: int, history: List[str]) -> str:
    lines = [f"Step {step}/18 | Day load: {obs.day_load}"]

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
            lines.append(f"  [{ev.event_id}] {ev.start}-{ev.end} | {ev.title} | {ev.event_type} | movable={ev.movable}")

    if obs.tasks:
        lines.append("\n=== TASKS ===")
        for t in obs.tasks[:6]:
            lines.append(f"  [{t.task_id}] {t.priority.upper()} | {t.title} | due={t.due} | {t.estimated_effort_hours:.1f}h | {t.status}")

    if history:
        lines.append("\n=== RECENT ACTIONS ===")
        for h in history[-4:]:
            lines.append(f"  {h}")

    lines.append("\nRespond with exactly one JSON action object.")
    return "\n".join(lines)[:6000]


def get_model_action(client: OpenAI, obs, step: int, history: List[str]) -> DailyPlanAction:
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
        if text.startswith("```"):
            text = text.strip("`")
            if text.startswith("json"):
                text = text[4:]
        data = json.loads(text.strip())
        return DailyPlanAction(**data)
    except Exception as exc:
        print(f"[DEBUG] Model parse error: {exc}", flush=True)
        fallbacks = [
            DailyPlanAction(tool="Email.list_recent", params={"time_window": "today", "filters": {"unread": True}}),
            DailyPlanAction(tool="Cal.list", params={"day": "today"}),
            DailyPlanAction(tool="Tasks.list", params={"filter": "open"}),
            DailyPlanAction(tool="Env.commit_plan", params={}),
        ]
        return fallbacks[step % len(fallbacks)]


async def main() -> None:
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    if IMAGE_NAME:
        env = await DailyPlanEnv.from_docker_image(IMAGE_NAME)
    else:
        server_url = os.getenv("ENV_SERVER_URL", "http://localhost:8000")
        env = DailyPlanEnv(base_url=server_url)

    requested_tasks = [t.strip() for t in os.getenv("DAILY_PLAN_TASKS", "").split(",") if t.strip()]
    tasks_to_run = requested_tasks or TASKS
    aggregate_scores: List[float] = []

    log_start(task=TASK_NAME, env=BENCHMARK, model=MODEL_NAME)

    try:
        async with env:
            for task_name in tasks_to_run:
                print(f"[TASK] start={task_name}", flush=True)
                history: List[str] = []
                rewards: List[float] = []
                steps_taken = 0
                score = 0.0
                success = False

                obs, info = await env.reset(task=task_name)

                for step in range(1, MAX_STEPS + 1):
                    if getattr(obs, "committed", False):
                        break

                    action = get_model_action(client, obs, step, history)
                    action_str = json.dumps(action.model_dump(), separators=(",", ":"))

                    try:
                        obs, reward, done, info = await env.step(action)
                    except Exception as step_err:
                        print(f"[DEBUG] Step error ({task_name}): {step_err}", flush=True)
                        done = False
                        reward = 0.0
                        obs_dict = {
                            "last_action_result": str(step_err),
                            "committed": False,
                            "emails": [],
                            "calendar_events": [],
                            "tasks": [],
                            "step": step,
                            "day_load": "medium",
                            "booking_options": [],
                            "tool_catalog": [],
                            "shock_event": None,
                        }
                        from daily_plan_env.models import DailyPlanObservation

                        obs = DailyPlanObservation(**obs_dict)

                    error = None
                    if hasattr(obs, "last_action_result") and obs.last_action_result.startswith("ERROR"):
                        error = obs.last_action_result[:100]

                    rewards.append(reward)
                    steps_taken = step
                    log_step(step=step, action=f"task={task_name} {action_str}", reward=reward, done=done, error=error)
                    history.append(f"Step {step}: {action.tool} -> {getattr(obs, 'last_action_result', '')[:60]}")

                    if done:
                        break

                try:
                    grade = await env.grade()
                except Exception:
                    grade = {}

                summary = grade.get("summary", {}) if isinstance(grade, dict) else {}
                details = grade.get("details", {}) if isinstance(grade, dict) else {}
                if "score" in summary:
                    score = float(summary.get("score", 0.0))
                else:
                    max_possible = 1.0 + MAX_STEPS * 0.2
                    raw_score = sum(rewards)
                    score = max(0.0, min(1.0, (raw_score + 1.0) / (max_possible + 1.0)))

                success = bool(summary.get("pass", score >= SUCCESS_SCORE_THRESHOLD))
                aggregate_scores.append(score)
                log_end(success=success, steps=steps_taken, score=score, rewards=rewards)
                if details:
                    print(f"[GRADE] task={task_name} details={json.dumps(details, separators=(',', ':'))}", flush=True)

            if aggregate_scores:
                avg_score = sum(aggregate_scores) / len(aggregate_scores)
            else:
                avg_score = 0.0
            print(f"[END_ALL] tasks={len(tasks_to_run)} avg_score={avg_score:.3f}", flush=True)

    except Exception as e:
        print(f"[DEBUG] Episode error: {e}", flush=True)
        import traceback

        traceback.print_exc(file=sys.stdout)


if __name__ == "__main__":
    asyncio.run(main())
