"""Compatibility task registry for validators that import tasks from repo root."""

from daily_plan_env.tasks import (  # re-export
    TASKS,
    TASKS_WITH_GRADERS,
    GRADERS,
    Task,
    grade_email_triage,
    grade_task_completion,
    grade_full_plan,
)

tasks = TASKS
TASK_GRADERS = {
    "basic_day_planning": grade_email_triage,
    "constraint_aware_planning": grade_task_completion,
    "adaptive_replanning": grade_full_plan,
}

__all__ = [
    "Task",
    "TASKS",
    "TASKS_WITH_GRADERS",
    "GRADERS",
    "tasks",
    "TASK_GRADERS",
    "grade_email_triage",
    "grade_task_completion",
    "grade_full_plan",
]
