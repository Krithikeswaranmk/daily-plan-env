from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class EmailItem(BaseModel):
    thread_id: str
    subject: str
    sender_role: str  # "manager", "client", "colleague", "system"
    labels: List[str] = Field(default_factory=list)
    unread: bool = True
    body_preview: Optional[str] = None


class CalendarEvent(BaseModel):
    event_id: str
    start: str  # "HH:MM"
    end: str  # "HH:MM"
    title: str
    event_type: str  # "focus", "external", "work"
    movable: bool = True
    tags: List[str] = Field(default_factory=list)


class TaskItem(BaseModel):
    task_id: str
    title: str
    priority: str  # "low", "med", "high", "critical"
    due: str  # "today", "tomorrow"
    status: str  # "open", "in_progress", "done"
    estimated_effort_hours: float = 1.0
    origin_thread_id: Optional[str] = None


class BookingOption(BaseModel):
    option_id: str
    kind: str  # "room", "ride", "call_link"
    time_window: str
    available: bool = True


class DailyPlanAction(BaseModel):
    tool: str
    params: Dict[str, Any] = Field(default_factory=dict)


class DailyPlanObservation(BaseModel):
    emails: List[EmailItem] = Field(default_factory=list)
    calendar_events: List[CalendarEvent] = Field(default_factory=list)
    tasks: List[TaskItem] = Field(default_factory=list)
    booking_options: List[BookingOption] = Field(default_factory=list)
    last_action_result: str = ""
    committed: bool = False
    step: int = 0
    day_load: str = "medium"  # "light", "medium", "heavy"
    shock_event: Optional[str] = None
    tool_catalog: List[str] = Field(default_factory=list)


class DailyPlanState(BaseModel):
    episode_id: str
    step_count: int = 0
    max_steps: int = 18
    done: bool = False
    score: float = 0.0
    tasks_completed: int = 0
    emails_triaged: int = 0
    bookings_made: int = 0
    plan_committed: bool = False
    day_load: str = "medium"
