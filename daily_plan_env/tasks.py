"""
Three graded tasks for the Daily Plan Synthesis environment.
Each task has: description, difficulty, and a grader function.
Graders accept a DailyPlanState and return a float in [0.0, 1.0].
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from daily_plan_env.models import DailyPlanState


STRICT_MIN_SCORE = 0.05
STRICT_MAX_SCORE = 0.95


def _strict_score(raw: float) -> float:
    """Clamp grader score to strict validator-safe bounds: 0 < score < 1."""
    return max(STRICT_MIN_SCORE, min(STRICT_MAX_SCORE, raw))


@dataclass
class Task:
    name: str
    description: str
    difficulty: str  # "easy", "medium", "hard"
    grader: Callable[[DailyPlanState], float]


def grade_email_triage(state: DailyPlanState) -> float:
    """
    EASY: Agent must triage at least 2 emails (label them).
    Score: 0.0 (0 triaged) -> 0.5 (1 triaged) -> 1.0 (2+ triaged)
    """
    triaged = getattr(state, "emails_triaged", 0)
    if triaged >= 2:
        raw = 1.0
        return _strict_score(raw)
    if triaged == 1:
        raw = 0.5
        return _strict_score(raw)
    raw = 0.0
    return _strict_score(raw)


def grade_task_completion(state: DailyPlanState) -> float:
    """
    MEDIUM: Agent must complete at least 1 critical task AND triage 2 emails.
    Score: partial credit for each component.
    """
    score = 0.0
    if getattr(state, "tasks_completed", 0) >= 1:
        score += 0.6
    if getattr(state, "emails_triaged", 0) >= 2:
        score += 0.4
    raw = min(1.0, score)
    return _strict_score(raw)


def grade_full_plan(state: DailyPlanState) -> float:
    """
    HARD: Agent must complete a critical task, triage 3 emails,
    make a booking, AND commit within 15 steps.
    Score: partial credit for each component.
    """
    score = 0.0
    if getattr(state, "tasks_completed", 0) >= 1:
        score += 0.35
    triaged = getattr(state, "emails_triaged", 0)
    score += min(0.35, triaged * 0.12)
    if getattr(state, "bookings_made", 0) >= 1:
        score += 0.2
    if getattr(state, "plan_committed", False) and getattr(state, "step_count", 18) <= 15:
        score += 0.1
    raw = min(1.0, score)
    return _strict_score(raw)


TASKS = [
    Task(
        name="basic_day_planning",
        description="Build a feasible plan from emails and tasks. No shock event.",
        difficulty="easy",
        grader=grade_email_triage,
    ),
    Task(
        name="constraint_aware_planning",
        description="Avoid hidden constraint windows and handle 2 critical emails.",
        difficulty="medium",
        grader=grade_task_completion,
    ),
    Task(
        name="adaptive_replanning",
        description="Handle a guaranteed mid-episode shock event under hidden constraints.",
        difficulty="hard",
        grader=grade_full_plan,
    ),
]

# Static compatibility metadata for validators that parse this module directly.
TASKS_WITH_GRADERS = [
    {
        "task_id": task.name,
        "name": task.name,
        "difficulty": task.difficulty,
        "description": task.description,
        "has_grader": True,
        "grader_endpoint": f"/grade/{task.name}",
        "grader_method": "GET",
        "score_range": [STRICT_MIN_SCORE, STRICT_MAX_SCORE],
        "min_score": STRICT_MIN_SCORE,
        "max_score": STRICT_MAX_SCORE,
    }
    for task in TASKS
]

GRADERS = TASKS_WITH_GRADERS
