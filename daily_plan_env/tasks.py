"""
Three graded tasks for the Daily Plan Synthesis environment.
Each task has: description, difficulty, and a grader function.
Graders accept a DailyPlanState and return a float in [0.0, 1.0].
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from daily_plan_env.models import DailyPlanState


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
        return 1.0
    if triaged == 1:
        return 0.5
    return 0.0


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
    return min(1.0, score)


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
    return min(1.0, score)


TASKS = [
    Task(
        name="email_triage",
        description="Triage at least 2 emails by labeling them appropriately (CRITICAL, WORK, SOCIAL, FYI, or LATER).",
        difficulty="easy",
        grader=grade_email_triage,
    ),
    Task(
        name="task_and_triage",
        description="Complete at least 1 critical task AND triage at least 2 emails within the episode.",
        difficulty="medium",
        grader=grade_task_completion,
    ),
    Task(
        name="full_daily_plan",
        description="Complete a critical task, triage 3 emails, make a booking, and commit the plan within 15 steps.",
        difficulty="hard",
        grader=grade_full_plan,
    ),
]
