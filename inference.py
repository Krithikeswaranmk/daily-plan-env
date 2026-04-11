from __future__ import annotations

import asyncio
import json
import os
import textwrap
from typing import List, Optional

from openai import OpenAI

from daily_plan_env.client import DailyPlanEnv
from daily_plan_env.models import DailyPlanAction, DailyPlanObservation

API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
HF_TOKEN = os.getenv("HF_TOKEN")
ENV_SERVER_URL = os.getenv("ENV_SERVER_URL", "http://localhost:8000")
TASK_NAME = "daily_plan_synthesis"
ENV_NAME = "daily_plan_env"
MAX_STEPS = 18
TEMPERATURE = 0.3
MAX_TOKENS = 400
SUCCESS_SCORE_THRESHOLD = 0.4
TASKS_TO_RUN = ["basic_day_planning", "constraint_aware_planning", "adaptive_replanning"]

SYSTEM_PROMPT = textwrap.dedent(
    """
You are an expert daily plan synthesis agent.
Return ONLY one JSON action object with keys: tool, params.
Prioritize useful actions, avoid invalid actions, and commit within 18 steps.
"""
).strip()


def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action_json: str, reward: float, done: bool, error: Optional[str]) -> None:
    done_val = str(done).lower()
    error_val = "null" if not error else error.replace("\n", " ").replace("\r", " ").strip()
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


def _obs_to_prompt(obs: DailyPlanObservation, step: int) -> str:
    lines = [f"Step {step}/{MAX_STEPS}", f"Day load: {obs.day_load}"]
    if obs.shock_event:
        lines.append(f"Shock event: {obs.shock_event}")
    if obs.last_action_result:
        lines.append(f"Last result: {obs.last_action_result}")

    if obs.emails:
        lines.append("Emails:")
        for e in obs.emails[:5]:
            lines.append(f"- {e.thread_id} | {e.sender_role} | {e.subject} | unread={e.unread}")

    if obs.tasks:
        lines.append("Tasks:")
        for t in obs.tasks[:6]:
            lines.append(f"- {t.task_id} | {t.priority} | {t.title} | {t.status}")

    if obs.calendar_events:
        lines.append("Calendar:")
        for ev in obs.calendar_events[:6]:
            lines.append(f"- {ev.event_id} | {ev.start}-{ev.end} | {ev.title}")

    lines.append("Return one JSON action.")
    return "\n".join(lines)


def _fallback_action(step: int) -> DailyPlanAction:
    fallback_actions = [
        DailyPlanAction(
            tool="Email.list_recent",
            params={"time_window": "today", "filters": {"unread": True}},
        ),
        DailyPlanAction(tool="Tasks.list", params={"filter": "critical"}),
        DailyPlanAction(tool="Cal.list", params={"day": "today"}),
        DailyPlanAction(tool="Env.commit_plan", params={}),
    ]
    return fallback_actions[(step - 1) % len(fallback_actions)]


def _get_model_action(client: OpenAI, obs: DailyPlanObservation, step: int) -> DailyPlanAction:
    prompt = _obs_to_prompt(obs, step)
    try:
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
        if content.startswith("```"):
            content = content.strip("`")
            if content.startswith("json"):
                content = content[4:]
        action_data = json.loads(content.strip())
        return DailyPlanAction(**action_data)
    except Exception:
        return _fallback_action(step)


async def run_task(client: OpenAI, task_name: str) -> tuple[bool, int, float, List[float]]:
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    async with DailyPlanEnv(base_url=ENV_SERVER_URL) as env:
        obs, _ = await env.reset(task=task_name)

        for step in range(1, MAX_STEPS + 1):
            action = _get_model_action(client, obs, step)
            action_json = json.dumps(action.model_dump(), separators=(",", ":"))

            error_msg = None
            try:
                obs, reward, done, _ = await env.step(action)
            except Exception as e:
                reward = 0.0
                done = False
                error_msg = str(e)
                obs = DailyPlanObservation(
                    emails=[],
                    calendar_events=[],
                    tasks=[],
                    booking_options=[],
                    last_action_result=error_msg,
                    committed=False,
                    step=step,
                    day_load="medium",
                    shock_event=None,
                    tool_catalog=[],
                )

            if not error_msg and obs.last_action_result.startswith("ERROR"):
                error_msg = obs.last_action_result

            rewards.append(reward)
            steps_taken = step
            log_step(step=step, action_json=action_json, reward=reward, done=done, error=error_msg)

            if done:
                break

        try:
            score = await env.grade()
        except Exception:
            max_possible = 1.0 + MAX_STEPS * 0.2
            raw_rewards = sum(rewards)
            score = max(0.0, min(1.0, (raw_rewards + 1.0) / (max_possible + 1.0)))

        success = score >= SUCCESS_SCORE_THRESHOLD

    return success, steps_taken, score, rewards


async def main() -> None:
    if not HF_TOKEN:
        raise RuntimeError("HF_TOKEN environment variable is required")

    client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)

    for task_name in TASKS_TO_RUN:
        log_start(task=task_name, env=ENV_NAME, model=MODEL_NAME)
        success, steps_taken, score, rewards = await run_task(client, task_name)
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


if __name__ == "__main__":
    asyncio.run(main())
