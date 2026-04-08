from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field
import uuid
import random

# Tool families
TOOL_EMAIL = "Email"
TOOL_CAL = "Cal"
TOOL_TASKS = "Tasks"
TOOL_BOOKINGS = "Bookings"
TOOL_ENV = "Env"

# Priority levels
PRIORITY_LOW = "low"
PRIORITY_MED = "med"
PRIORITY_HIGH = "high"
PRIORITY_CRITICAL = "critical"

# Task status
STATUS_OPEN = "open"
STATUS_IN_PROGRESS = "in_progress"
STATUS_DONE = "done"

# Tool status in catalog
TOOL_STATUS_PREFERRED = "preferred"
TOOL_STATUS_LEGACY = "legacy"
TOOL_STATUS_DEPRECATED = "deprecated"

# Event types
EVENT_INTERNAL = "internal"
EVENT_EXTERNAL = "external"

# Phase identifiers
PHASE_1 = "P1_9to5"  # Classic 9-5, moderate meeting tolerance
PHASE_2 = "P2_11to7"  # Late start, hates mornings
PHASE_3 = "P3_flex_family"  # Flexible hours, family constraints evenings


class DailyPlanAction(BaseModel):
    """
    Single action taken by the agent.

    The tool field must be one of:
        Email.list_recent
        Email.get
        Email.add_label
        Email.send_reply
        Cal.list
        Cal.create_event
        Cal.move_event
        Tasks.list
        Tasks.create
        Tasks.update
        Bookings.search
        Bookings.book
        Env.commit_plan
        Env.get_tool_catalog

    params dict keys depend on tool:
        Email.list_recent:   {"time_window": "today|week", "filters": {"unread": bool, "from_role": "boss|family|colleague"}}
        Email.get:           {"thread_id": str}
        Email.add_label:     {"thread_id": str, "label": "CRITICAL|WORK|SOCIAL|FYI|LATER"}
        Email.send_reply:    {"thread_id": str, "text": str}
        Cal.list:            {"day": "today|YYYY-MM-DD"}
        Cal.create_event:    {"start": "HH:MM", "end": "HH:MM", "title": str, "tags": list[str]}
        Cal.move_event:      {"event_id": str, "new_start": "HH:MM", "new_end": "HH:MM"}
        Tasks.list:          {"filter": "all|open|critical"}
        Tasks.create:        {"title": str, "due": "today|tomorrow|YYYY-MM-DD", "priority": str, "origin_thread_id": str|None}
        Tasks.update:        {"task_id": str, "fields": {"status": str, "due": str, "priority": str}}
        Bookings.search:     {"kind": "room|ride|call_link", "time_window": "HH:MM-HH:MM"}
        Bookings.book:       {"option_id": str}
        Env.commit_plan:     {}
        Env.get_tool_catalog: {}
    """

    tool: str
    params: Dict[str, Any] = Field(default_factory=dict)


class EmailThread(BaseModel):
    thread_id: str
    subject: str
    sender_role: str
    unread: bool
    snippet: str
    labels: List[str] = Field(default_factory=list)


class CalendarEvent(BaseModel):
    event_id: str
    start: str
    end: str
    title: str
    event_type: str
    movable: bool
    is_hidden: bool = False


class Task(BaseModel):
    task_id: str
    title: str
    due: str
    priority: str
    estimated_effort_hours: float
    status: str


class BookingOption(BaseModel):
    option_id: str
    kind: str
    time_slot: str
    description: str


class ToolCatalogEntry(BaseModel):
    name: str
    status: str
    description: str
    args: Dict[str, str]


class DailyPlanObservation(BaseModel):
    emails: List[EmailThread] = Field(default_factory=list)
    calendar_events: List[CalendarEvent] = Field(default_factory=list)
    tasks: List[Task] = Field(default_factory=list)
    task_name: Optional[str] = None
    last_action_result: str = ""
    day_load: str = "medium"
    step: int = 0
    booking_options: List[BookingOption] = Field(default_factory=list)
    tool_catalog: List[ToolCatalogEntry] = Field(default_factory=list)
    committed: bool = False
    shock_event: Optional[str] = None
    grade_summary: Optional[Dict[str, Any]] = None


class HiddenConstraintWindow(BaseModel):
    start: str
    end: str
    reason: str


class HiddenEmailThread(EmailThread):
    is_critical: bool = False
    true_commitment_time: Optional[str] = None


class HiddenCalendarEvent(CalendarEvent):
    is_constraint: bool = False


class HiddenTask(Task):
    true_effort_hours: float = 1.0
    is_critical: bool = False


class DailyPlanState(BaseModel):
    """Full hidden state - only available via /state endpoint for debugging."""

    phase: str
    task_name: Optional[str] = None
    episode_number: int
    working_hours_start: str
    working_hours_end: str
    energy_pattern: str
    constraint_windows: List[HiddenConstraintWindow]
    all_emails: List[HiddenEmailThread]
    all_calendar_events: List[HiddenCalendarEvent]
    all_tasks: List[HiddenTask]
    committed: bool
    shock_injected: bool
    shock_step: Optional[int]
    total_violations: int
    feasibility_score: float
    criticality_score: float
    step: int
    phase_episode_count: int
    constraint_violation_history: List[int]
