"""Compatibility task registry for validators that import tasks from repo root."""

from daily_plan_env.tasks import (  # re-export
    TASKS,
    Task,
    grade_email_triage,
    grade_task_completion,
    grade_full_plan,
)

__all__ = [
    "Task",
    "TASKS",
    "grade_email_triage",
    "grade_task_completion",
    "grade_full_plan",
]
