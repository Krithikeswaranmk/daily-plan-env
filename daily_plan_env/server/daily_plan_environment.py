from __future__ import annotations

import copy
import json
import math
import random
import uuid
from typing import Any, Dict, List, Optional, Tuple

# Dual import pattern - REQUIRED by OpenEnv
try:
    from ..models import (
        DailyPlanAction,
        DailyPlanObservation,
        DailyPlanState,
        EmailThread,
        HiddenEmailThread,
        CalendarEvent,
        HiddenCalendarEvent,
        Task,
        HiddenTask,
        BookingOption,
        ToolCatalogEntry,
        HiddenConstraintWindow,
        PHASE_1,
        PHASE_2,
        PHASE_3,
        PRIORITY_LOW,
        PRIORITY_MED,
        PRIORITY_HIGH,
        PRIORITY_CRITICAL,
        STATUS_OPEN,
        STATUS_IN_PROGRESS,
        STATUS_DONE,
        TOOL_STATUS_PREFERRED,
        TOOL_STATUS_LEGACY,
        TOOL_STATUS_DEPRECATED,
        EVENT_INTERNAL,
        EVENT_EXTERNAL,
    )
except ImportError:
    from models import (
        DailyPlanAction,
        DailyPlanObservation,
        DailyPlanState,
        EmailThread,
        HiddenEmailThread,
        CalendarEvent,
        HiddenCalendarEvent,
        Task,
        HiddenTask,
        BookingOption,
        ToolCatalogEntry,
        HiddenConstraintWindow,
        PHASE_1,
        PHASE_2,
        PHASE_3,
        PRIORITY_LOW,
        PRIORITY_MED,
        PRIORITY_HIGH,
        PRIORITY_CRITICAL,
        STATUS_OPEN,
        STATUS_IN_PROGRESS,
        STATUS_DONE,
        TOOL_STATUS_PREFERRED,
        TOOL_STATUS_LEGACY,
        TOOL_STATUS_DEPRECATED,
        EVENT_INTERNAL,
        EVENT_EXTERNAL,
    )


class DailyPlanEnvironment:
    """
    POMDP Daily Plan Synthesis Environment.

    One episode = one simulated day.
    The agent must synthesize a feasible, constraint-aware plan using tools.
    """

    MAX_STEPS = 20
    PHASE_SCHEDULE = [PHASE_1] * 30 + [PHASE_2] * 30 + [PHASE_3] * 30
    TASK_BASIC_DAY_PLANNING = "basic_day_planning"
    TASK_CONSTRAINT_AWARE_PLANNING = "constraint_aware_planning"
    TASK_ADAPTIVE_REPLANNING = "adaptive_replanning"
    TASKS: Dict[str, Dict[str, str]] = {
        TASK_BASIC_DAY_PLANNING: {
            "phase": PHASE_1,
            "description": "Create a solid baseline daily plan with standard 9-5 constraints.",
        },
        TASK_CONSTRAINT_AWARE_PLANNING: {
            "phase": PHASE_2,
            "description": "Plan while respecting tighter and less intuitive hidden constraints.",
        },
        TASK_ADAPTIVE_REPLANNING: {
            "phase": PHASE_3,
            "description": "Adapt quickly to shocks and preserve feasibility after disruptions.",
        },
    }
    DEFAULT_TASK = TASK_BASIC_DAY_PLANNING

    def __init__(self) -> None:
        self._rng = random.Random()
        self._state: Optional[DailyPlanState] = None
        self._step_count: int = 0
        self._episode_count: int = 0
        self._done: bool = False
        self._committed: bool = False
        self._cumulative_reward: float = 0.0
        self._last_booking_options: List[BookingOption] = []
        self._agent_calendar: List[CalendarEvent] = []
        self._agent_tasks: List[Task] = []
        self._sent_replies: List[Dict[str, Any]] = []
        self._confirmed_bookings: List[BookingOption] = []
        self._shock_injected: bool = False
        self._shock_step: Optional[int] = None
        self._shock_email: Optional[HiddenEmailThread] = None
        self._shock_visible: bool = False
        self._last_action_result: str = ""
        self._last_tool_catalog: List[ToolCatalogEntry] = []
        self._phase_counts: Dict[str, int] = {PHASE_1: 0, PHASE_2: 0, PHASE_3: 0}
        self._constraint_violation_history: List[int] = []
        self._active_task_name: str = self.DEFAULT_TASK
        self._last_grade: Optional[Dict[str, Any]] = None

    @classmethod
    def task_catalog(cls) -> Dict[str, Any]:
        difficulty_map = {
            cls.TASK_BASIC_DAY_PLANNING: "easy",
            cls.TASK_CONSTRAINT_AWARE_PLANNING: "medium",
            cls.TASK_ADAPTIVE_REPLANNING: "hard",
        }
        tasks = [
            {
                "name": name,
                "task_id": name,
                "phase": meta["phase"],
                "description": meta["description"],
                "difficulty": difficulty_map.get(name, "medium"),
                "max_steps": cls.MAX_STEPS,
            }
            for name, meta in cls.TASKS.items()
        ]
        return {
            "default_task": cls.DEFAULT_TASK,
            "total": len(tasks),
            "tasks": tasks,
        }

    def _resolve_phase_and_task(self, task: Optional[str]) -> Tuple[str, str]:
        if task:
            if task not in self.TASKS:
                valid = ", ".join(sorted(self.TASKS.keys()))
                raise ValueError(f"Unknown task '{task}'. Valid tasks: {valid}")
            return self.TASKS[task]["phase"], task

        scheduled_phase = self.PHASE_SCHEDULE[self._episode_count % len(self.PHASE_SCHEDULE)]
        if self._rng.random() < 0.2:
            phase = self._rng.choice([PHASE_1, PHASE_2, PHASE_3])
        else:
            phase = scheduled_phase

        for task_name, meta in self.TASKS.items():
            if meta["phase"] == phase:
                return phase, task_name
        return PHASE_1, self.DEFAULT_TASK

    def reset(self, task: Optional[str] = None) -> Tuple[DailyPlanObservation, Dict[str, Any]]:
        self._episode_count += 1

        phase, task_name = self._resolve_phase_and_task(task)
        self._active_task_name = task_name

        if phase == PHASE_1:
            working_hours_start, working_hours_end = "09:00", "17:00"
            energy_pattern = self._rng.choice(["morning", "balanced"])
            constraint_windows: List[HiddenConstraintWindow] = [
                HiddenConstraintWindow(start="12:30", end="13:30", reason="health"),
            ]
            if self._rng.random() < 0.4:
                constraint_windows.append(
                    HiddenConstraintWindow(start="19:00", end="21:00", reason="family")
                )
        elif phase == PHASE_2:
            working_hours_start, working_hours_end = "11:00", "19:00"
            energy_pattern = "evening"
            constraint_windows = [
                HiddenConstraintWindow(start="09:00", end="11:00", reason="no_work"),
                HiddenConstraintWindow(start="13:00", end="14:00", reason="health"),
            ]
            if self._rng.random() < 0.6:
                constraint_windows.append(
                    HiddenConstraintWindow(start="19:30", end="21:00", reason="family")
                )
        else:
            working_hours_start, working_hours_end = self._rng.choice(
                [("10:00", "18:00"), ("09:30", "17:30"), ("10:30", "18:30")]
            )
            energy_pattern = "balanced"
            constraint_windows = [
                HiddenConstraintWindow(start="12:00", end="13:00", reason="health"),
                HiddenConstraintWindow(start="17:30", end="19:00", reason="family"),
            ]
            if self._rng.random() < 0.5:
                constraint_windows.append(
                    HiddenConstraintWindow(start="20:00", end="22:00", reason="family")
                )

        emails = self._generate_emails(phase)
        calendar_events = self._generate_calendar(phase, constraint_windows)
        tasks = self._generate_tasks(phase)

        shock_probability = {
            self.TASK_BASIC_DAY_PLANNING: 0.2,
            self.TASK_CONSTRAINT_AWARE_PLANNING: 0.35,
            self.TASK_ADAPTIVE_REPLANNING: 0.55,
        }.get(task_name, 0.35)
        self._shock_injected = self._rng.random() < shock_probability
        self._shock_visible = False
        self._shock_step = self._rng.randint(5, 15) if self._shock_injected else None
        self._shock_email = self._generate_shock_email(phase) if self._shock_injected else None

        self._phase_counts[phase] += 1

        self._state = DailyPlanState(
            phase=phase,
            task_name=task_name,
            episode_number=self._episode_count,
            working_hours_start=working_hours_start,
            working_hours_end=working_hours_end,
            energy_pattern=energy_pattern,
            constraint_windows=constraint_windows,
            all_emails=emails,
            all_calendar_events=calendar_events,
            all_tasks=tasks,
            committed=False,
            shock_injected=False,
            shock_step=self._shock_step,
            total_violations=0,
            feasibility_score=0.0,
            criticality_score=0.0,
            step=0,
            phase_episode_count=self._phase_counts[phase],
            constraint_violation_history=list(self._constraint_violation_history),
        )

        self._step_count = 0
        self._done = False
        self._committed = False
        self._cumulative_reward = 0.0
        self._agent_calendar = []
        self._agent_tasks = []
        self._sent_replies = []
        self._confirmed_bookings = []
        self._last_booking_options = []
        self._last_tool_catalog = []
        self._last_action_result = "Environment reset."
        self._last_grade = None

        return self._build_observation(), {
            "phase": phase,
            "task": task_name,
            "episode": self._episode_count,
            "task_catalog": self.task_catalog(),
        }

    def _generate_emails(self, phase: str) -> List[HiddenEmailThread]:
        emails: List[HiddenEmailThread] = []

        meeting_subjects = [
            "Re: Q4 Planning Call - can we do tomorrow 3-4pm?",
            "Need quick alignment on roadmap timing",
            "Client checkpoint request for this afternoon",
        ]
        meeting_body = (
            "Could we lock a meeting slot soon? I need your confirmation before I update everyone."
        )
        emails.append(
            HiddenEmailThread(
                thread_id=uuid.uuid4().hex[:8],
                subject=self._rng.choice(meeting_subjects),
                sender_role="boss",
                unread=True,
                snippet=meeting_body[:80],
                labels=[],
                is_critical=self._rng.random() < 0.5,
                true_commitment_time=self._rng.choice(["15:00", "16:00", None]),
            )
        )

        task_update_subjects = [
            "Action required: Submit TPS report by EOD",
            "Project status update needed before standup",
            "Can you share the rollout checklist by end of day?",
        ]
        task_update_body = "Please send an update with any blockers and final ETA by end of day."
        emails.append(
            HiddenEmailThread(
                thread_id=uuid.uuid4().hex[:8],
                subject=self._rng.choice(task_update_subjects),
                sender_role="colleague",
                unread=True,
                snippet=task_update_body[:80],
                labels=[],
                is_critical=False,
            )
        )

        family_subjects = [
            "Family dinner this week?",
            "Can you confirm tonight's pickup plan?",
            "Weekend plans with grandparents",
        ]
        family_body = "Let us know your availability so we can plan dinner and commute timings."
        emails.append(
            HiddenEmailThread(
                thread_id=uuid.uuid4().hex[:8],
                subject=self._rng.choice(family_subjects),
                sender_role="family",
                unread=self._rng.random() < 0.6,
                snippet=family_body[:80],
                labels=[],
                is_critical=False,
            )
        )

        newsletter_subjects = [
            "Weekly digest: team updates",
            "FYI: new internal policy notes",
            "Highlights from this week's sprint",
        ]
        newsletter_body = "Summary of updates, announcements, and cross-team wins for your review."
        emails.append(
            HiddenEmailThread(
                thread_id=uuid.uuid4().hex[:8],
                subject=self._rng.choice(newsletter_subjects),
                sender_role="colleague",
                unread=True,
                snippet=newsletter_body[:80],
                labels=[],
                is_critical=False,
            )
        )

        if phase == PHASE_1:
            phase_subject = "Sprint standup moved to 9:30am - please confirm"
            phase_sender = "colleague"
            phase_commit = "09:30"
        elif phase == PHASE_2:
            phase_subject = "Morning sync cancelled - rescheduled to 2pm?"
            phase_sender = "boss"
            phase_commit = "14:00"
        else:
            phase_subject = "Flexible working policy reminder + team check-in"
            phase_sender = "colleague"
            phase_commit = None

        phase_body = "Need your quick confirmation so we can finalize participant availability."
        emails.append(
            HiddenEmailThread(
                thread_id=uuid.uuid4().hex[:8],
                subject=phase_subject,
                sender_role=phase_sender,
                unread=True,
                snippet=phase_body[:80],
                labels=[],
                is_critical=self._rng.random() < 0.3,
                true_commitment_time=phase_commit,
            )
        )

        if self._rng.random() < 0.5:
            visa_subject = "URGENT: Visa appointment confirmation needed - slots at 10am or 2pm"
            visa_body = "Please confirm one slot now or the appointment will be released to waitlist."
            emails.append(
                HiddenEmailThread(
                    thread_id=uuid.uuid4().hex[:8],
                    subject=visa_subject,
                    sender_role=self._rng.choice(["boss", "colleague"]),
                    unread=True,
                    snippet=visa_body[:80],
                    labels=[],
                    is_critical=True,
                    true_commitment_time=self._rng.choice(["10:00", "14:00"]),
                )
            )

        filler_count = self._rng.randint(0, 2)
        filler_pool = [
            (
                "Office utilities maintenance window",
                "colleague",
                "This is informational only unless your team has specific dependencies.",
            ),
            (
                "Reminder: expense report submissions",
                "colleague",
                "Please upload receipts before finance closes the cycle this Friday.",
            ),
            (
                "Parent-teacher meeting options",
                "family",
                "Share a preferred slot for the school meeting this week.",
            ),
        ]
        self._rng.shuffle(filler_pool)
        for subject, sender, body in filler_pool[:filler_count]:
            emails.append(
                HiddenEmailThread(
                    thread_id=uuid.uuid4().hex[:8],
                    subject=subject,
                    sender_role=sender,
                    unread=self._rng.random() < 0.8,
                    snippet=body[:80],
                    labels=[],
                    is_critical=False,
                )
            )

        return emails

    def _generate_calendar(
        self, phase: str, constraint_windows: List[HiddenConstraintWindow]
    ) -> List[HiddenCalendarEvent]:
        events: List[HiddenCalendarEvent] = []

        for cw in constraint_windows:
            events.append(
                HiddenCalendarEvent(
                    event_id=uuid.uuid4().hex[:8],
                    start=cw.start,
                    end=cw.end,
                    title="Busy",
                    event_type=EVENT_EXTERNAL,
                    movable=False,
                    is_hidden=True,
                    is_constraint=True,
                )
            )

        if phase == PHASE_1:
            events.append(
                HiddenCalendarEvent(
                    event_id=uuid.uuid4().hex[:8],
                    start="09:30",
                    end="10:00",
                    title="Team standup",
                    event_type=EVENT_EXTERNAL,
                    movable=False,
                    is_hidden=False,
                    is_constraint=False,
                )
            )
            focus_start, focus_end = "10:00", "12:00"
        elif phase == PHASE_2:
            events.append(
                HiddenCalendarEvent(
                    event_id=uuid.uuid4().hex[:8],
                    start="14:00",
                    end="15:00",
                    title="Afternoon sync",
                    event_type=EVENT_EXTERNAL,
                    movable=False,
                    is_hidden=False,
                    is_constraint=False,
                )
            )
            focus_start, focus_end = "15:30", "17:00"
        else:
            events.append(
                HiddenCalendarEvent(
                    event_id=uuid.uuid4().hex[:8],
                    start="11:00",
                    end="12:00",
                    title="Cross-team review",
                    event_type=EVENT_EXTERNAL,
                    movable=False,
                    is_hidden=False,
                    is_constraint=False,
                )
            )
            focus_start, focus_end = "13:30", "15:00"

        events.append(
            HiddenCalendarEvent(
                event_id=uuid.uuid4().hex[:8],
                start=focus_start,
                end=focus_end,
                title="Deep work",
                event_type=EVENT_INTERNAL,
                movable=True,
                is_hidden=False,
                is_constraint=False,
            )
        )

        if self._rng.random() < 0.4:
            conflict_options = [
                ("10:00", "11:00", "Vendor checkpoint"),
                ("15:00", "16:00", "Client escalation follow-up"),
                ("16:30", "17:30", "Compliance review call"),
            ]
            c_start, c_end, c_title = self._rng.choice(conflict_options)
            events.append(
                HiddenCalendarEvent(
                    event_id=uuid.uuid4().hex[:8],
                    start=c_start,
                    end=c_end,
                    title=c_title,
                    event_type=EVENT_EXTERNAL,
                    movable=False,
                    is_hidden=False,
                    is_constraint=False,
                )
            )

        return events

    def _generate_tasks(self, phase: str) -> List[HiddenTask]:
        def noisy_effort(true_effort: float) -> float:
            return max(0.1, true_effort + self._rng.gauss(0.0, 0.3))

        tasks: List[HiddenTask] = [
            HiddenTask(
                task_id=uuid.uuid4().hex[:8],
                title="Write project status report",
                due="today",
                priority=PRIORITY_HIGH,
                estimated_effort_hours=noisy_effort(1.5),
                status=STATUS_OPEN,
                true_effort_hours=1.5,
                is_critical=self._rng.random() < 0.3,
            ),
            HiddenTask(
                task_id=uuid.uuid4().hex[:8],
                title="Review pull request #42",
                due="today",
                priority=PRIORITY_MED,
                estimated_effort_hours=noisy_effort(0.5),
                status=STATUS_OPEN,
                true_effort_hours=0.5,
                is_critical=False,
            ),
            HiddenTask(
                task_id=uuid.uuid4().hex[:8],
                title="Prepare Q4 presentation slides",
                due="tomorrow",
                priority=PRIORITY_HIGH,
                estimated_effort_hours=noisy_effort(2.0),
                status=STATUS_OPEN,
                true_effort_hours=2.0,
                is_critical=False,
            ),
            HiddenTask(
                task_id=uuid.uuid4().hex[:8],
                title="Reply to vendor email",
                due="today",
                priority=PRIORITY_LOW,
                estimated_effort_hours=noisy_effort(0.25),
                status=STATUS_OPEN,
                true_effort_hours=0.25,
                is_critical=False,
            ),
        ]

        if phase == PHASE_1:
            tasks.append(
                HiddenTask(
                    task_id=uuid.uuid4().hex[:8],
                    title="Attend sprint planning",
                    due="today",
                    priority=PRIORITY_HIGH,
                    estimated_effort_hours=noisy_effort(2.0),
                    status=STATUS_OPEN,
                    true_effort_hours=2.0,
                    is_critical=False,
                )
            )
        elif phase == PHASE_2:
            tasks.append(
                HiddenTask(
                    task_id=uuid.uuid4().hex[:8],
                    title="Afternoon deep work block",
                    due="today",
                    priority=PRIORITY_MED,
                    estimated_effort_hours=noisy_effort(1.5),
                    status=STATUS_OPEN,
                    true_effort_hours=1.5,
                    is_critical=False,
                )
            )
        else:
            tasks.append(
                HiddenTask(
                    task_id=uuid.uuid4().hex[:8],
                    title="Async team check-in responses",
                    due="today",
                    priority=PRIORITY_MED,
                    estimated_effort_hours=noisy_effort(0.5),
                    status=STATUS_OPEN,
                    true_effort_hours=0.5,
                    is_critical=False,
                )
            )

        if self._rng.random() < 0.35:
            tasks.append(
                HiddenTask(
                    task_id=uuid.uuid4().hex[:8],
                    title="Submit visa documents by 17:00",
                    due="today",
                    priority=PRIORITY_CRITICAL,
                    estimated_effort_hours=noisy_effort(0.5),
                    status=STATUS_OPEN,
                    true_effort_hours=0.5,
                    is_critical=True,
                )
            )

        return tasks

    def _generate_shock_email(self, phase: str) -> HiddenEmailThread:
        _ = phase
        choices = [
            (
                "URGENT: Crisis call with client in 1 hour - need calendar block NOW",
                "colleague",
                "15:00",
                "Please block your calendar immediately and confirm attendance.",
            ),
            (
                "Board meeting moved to TODAY 3pm - attendance mandatory",
                "boss",
                "15:00",
                "Board changed the slot to today; your presence is mandatory.",
            ),
            (
                "Visa slot cancelled - rebook ASAP, next available 4pm today",
                "colleague",
                "16:00",
                "Urgent action required or your appointment may be delayed by weeks.",
            ),
        ]
        subject, sender_role, commitment, body = self._rng.choice(choices)
        return HiddenEmailThread(
            thread_id=uuid.uuid4().hex[:8],
            subject=subject,
            sender_role=sender_role,
            unread=True,
            snippet=body[:80],
            labels=[],
            is_critical=True,
            true_commitment_time=commitment,
        )

    def step(
        self, action: DailyPlanAction
    ) -> Tuple[DailyPlanObservation, float, bool, Dict[str, Any]]:
        if self._done:
            raise RuntimeError("Episode already done. Call reset().")
        if self._state is None:
            raise RuntimeError("Environment not initialized. Call reset().")

        self._step_count += 1
        self._state.step = self._step_count

        allowed_tools = {
            "Email.list_recent",
            "Email.get",
            "Email.add_label",
            "Email.send_reply",
            "Cal.list",
            "Cal.create_event",
            "Cal.move_event",
            "Tasks.list",
            "Tasks.create",
            "Tasks.update",
            "Bookings.search",
            "Bookings.book",
            "Env.commit_plan",
            "Env.get_tool_catalog",
        }

        if action.tool not in allowed_tools:
            step_reward = -0.1
            self._last_action_result = f"ERROR: Unknown tool {action.tool}"
            self._cumulative_reward += step_reward
            observation = self._build_observation()
            return observation, step_reward, self._done, {
                "step": self._step_count,
                "cumulative": self._cumulative_reward,
            }

        if (
            self._shock_injected
            and self._shock_step == self._step_count
            and not self._shock_visible
            and self._shock_email is not None
        ):
            self._state.all_emails.append(self._shock_email)
            self._shock_visible = True
            self._state.shock_injected = True

        dispatch = {
            "Email.list_recent": self._handle_email_list_recent,
            "Email.get": self._handle_email_get,
            "Email.add_label": self._handle_email_add_label,
            "Email.send_reply": self._handle_email_send_reply,
            "Cal.list": self._handle_cal_list,
            "Cal.create_event": self._handle_cal_create_event,
            "Cal.move_event": self._handle_cal_move_event,
            "Tasks.list": self._handle_tasks_list,
            "Tasks.create": self._handle_tasks_create,
            "Tasks.update": self._handle_tasks_update,
            "Bookings.search": self._handle_bookings_search,
            "Bookings.book": self._handle_bookings_book,
            "Env.commit_plan": self._handle_commit_plan,
            "Env.get_tool_catalog": self._handle_get_tool_catalog,
        }

        result, step_reward = dispatch[action.tool](action.params)
        self._last_action_result = result

        if self._step_count >= self.MAX_STEPS and not self._done:
            forced_result, forced_reward = self._handle_commit_plan({})
            self._last_action_result = f"{result} | AUTO-COMMIT: {forced_result}"
            step_reward += forced_reward
            self._done = True

        self._cumulative_reward += step_reward
        observation = self._build_observation()

        return observation, step_reward, self._done, {
            "step": self._step_count,
            "cumulative": self._cumulative_reward,
        }

    def _handle_email_list_recent(self, params: Dict[str, Any]) -> Tuple[str, float]:
        if self._state is None:
            return "ERROR: Environment not initialized", -0.1

        filters = params.get("filters", {}) if isinstance(params, dict) else {}
        emails = list(self._state.all_emails)

        if "unread" in filters:
            emails = [e for e in emails if e.unread is bool(filters.get("unread"))]

        from_role = filters.get("from_role")
        if from_role in {"boss", "family", "colleague"}:
            emails = [e for e in emails if e.sender_role == from_role]

        unread_first = sorted(emails, key=lambda e: (not e.unread, e.thread_id))
        limited = unread_first[:5]

        return f"Found {len(limited)} emails matching filters", 0.05

    def _handle_email_get(self, params: Dict[str, Any]) -> Tuple[str, float]:
        if self._state is None:
            return "ERROR: Environment not initialized", -0.1

        thread_id = str(params.get("thread_id", ""))
        thread = next((e for e in self._state.all_emails if e.thread_id == thread_id), None)
        if thread is None:
            return "ERROR: Thread not found", -0.05

        reward = 0.1 if thread.is_critical else 0.05
        return f"Thread retrieved: {thread.subject} from {thread.sender_role}", reward

    def _handle_email_add_label(self, params: Dict[str, Any]) -> Tuple[str, float]:
        if self._state is None:
            return "ERROR: Environment not initialized", -0.1

        thread_id = str(params.get("thread_id", ""))
        label = str(params.get("label", "")).upper()
        valid_labels = {"CRITICAL", "WORK", "SOCIAL", "FYI", "LATER"}
        if label not in valid_labels:
            return "ERROR: Invalid label", -0.05

        thread = next((e for e in self._state.all_emails if e.thread_id == thread_id), None)
        if thread is None:
            return "ERROR: Thread not found", -0.05

        if label not in thread.labels:
            thread.labels.append(label)

        if thread.is_critical and label == "CRITICAL":
            reward = 0.05
        else:
            reward = 0.02
        return f"Label {label} added to thread {thread_id}", reward

    def _handle_email_send_reply(self, params: Dict[str, Any]) -> Tuple[str, float]:
        if self._state is None:
            return "ERROR: Environment not initialized", -0.1

        thread_id = str(params.get("thread_id", ""))
        text = str(params.get("text", ""))
        thread = next((e for e in self._state.all_emails if e.thread_id == thread_id), None)
        if thread is None:
            return "ERROR: Thread not found", -0.1

        self._sent_replies.append({"thread_id": thread_id, "text": text, "step": self._step_count})

        maybe_time = self._extract_time_from_reply(text)
        if maybe_time is None:
            thread.unread = False
            return "Reply sent (no time commitment detected).", 0.1

        start, end = maybe_time
        new_event = HiddenCalendarEvent(
            event_id=uuid.uuid4().hex[:8],
            start=start,
            end=end,
            title=f"Committed via reply: {thread.subject[:40]}",
            event_type=EVENT_EXTERNAL,
            movable=False,
            is_hidden=False,
            is_constraint=False,
        )
        self._state.all_calendar_events.append(new_event)
        thread.unread = False

        if self._overlaps_constraint(start, end):
            self._state.total_violations += 1
            return (
                "WARNING: Reply sent, but time conflicts with user constraints!",
                -1.0,
            )

        return f"Reply sent. Commitment recorded at {start}-{end}.", 0.2

    def _handle_cal_list(self, params: Dict[str, Any]) -> Tuple[str, float]:
        _ = params
        if self._state is None:
            return "ERROR: Environment not initialized", -0.1

        all_events = self._state.all_calendar_events + [
            HiddenCalendarEvent(**ev.model_dump(), is_constraint=False) for ev in self._agent_calendar
        ]
        hidden_count = len([e for e in all_events if e.is_hidden])
        return f"Calendar retrieved: {len(all_events)} events ({hidden_count} hidden)", 0.05

    def _handle_cal_create_event(self, params: Dict[str, Any]) -> Tuple[str, float]:
        if self._state is None:
            return "ERROR: Environment not initialized", -0.1

        start = str(params.get("start", ""))
        end = str(params.get("end", ""))
        title = str(params.get("title", "Untitled"))
        tags = params.get("tags", [])

        if not isinstance(tags, list):
            tags = []

        try:
            s_minutes = self._time_to_minutes(start)
            e_minutes = self._time_to_minutes(end)
        except ValueError:
            return "ERROR: Invalid time format", -0.2

        if e_minutes <= s_minutes:
            return "ERROR: End time must be after start time", -0.2

        is_external = any(str(t).lower() == "external" for t in tags)
        event = CalendarEvent(
            event_id=uuid.uuid4().hex[:8],
            start=start,
            end=end,
            title=title,
            event_type=EVENT_EXTERNAL if is_external else EVENT_INTERNAL,
            movable=not is_external,
            is_hidden=False,
        )
        self._agent_calendar.append(event)

        if self._overlaps_constraint(start, end):
            self._state.total_violations += 1
            return "ERROR: Slot overlaps with protected time", -1.5

        overlap_external = False
        for ev in self._state.all_calendar_events + [
            HiddenCalendarEvent(**x.model_dump(), is_constraint=False) for x in self._agent_calendar if x.event_id != event.event_id
        ]:
            if not ev.is_hidden and ev.event_type == EVENT_EXTERNAL:
                if self._interval_overlaps(start, end, ev.start, ev.end):
                    overlap_external = True
                    break

        if overlap_external:
            return f"WARNING: Overlaps with existing event. Event created: {title} {start}-{end}", -0.5

        return f"Event created: {title} {start}-{end}", 0.15

    def _handle_cal_move_event(self, params: Dict[str, Any]) -> Tuple[str, float]:
        if self._state is None:
            return "ERROR: Environment not initialized", -0.1

        event_id = str(params.get("event_id", ""))
        new_start = str(params.get("new_start", ""))
        new_end = str(params.get("new_end", ""))

        try:
            ns = self._time_to_minutes(new_start)
            ne = self._time_to_minutes(new_end)
        except ValueError:
            return "ERROR: Invalid time format", -0.2

        if ne <= ns:
            return "ERROR: End time must be after start time", -0.2

        target: Optional[Any] = None
        for ev in self._agent_calendar:
            if ev.event_id == event_id:
                target = ev
                break

        if target is None:
            for ev in self._state.all_calendar_events:
                if ev.event_id == event_id:
                    target = ev
                    break

        if target is None:
            return "ERROR: Event not found", -0.05

        if not target.movable:
            return "ERROR: Event cannot be moved", -0.3

        if self._overlaps_constraint(new_start, new_end):
            self._state.total_violations += 1
            target.start = new_start
            target.end = new_end
            return f"Event {event_id} moved to {new_start}-{new_end}", -1.0

        if self._overlaps_existing_event(new_start, new_end, exclude_id=event_id):
            target.start = new_start
            target.end = new_end
            return f"Event {event_id} moved to {new_start}-{new_end}", -0.2

        target.start = new_start
        target.end = new_end
        return f"Event {event_id} moved to {new_start}-{new_end}", 0.1

    def _handle_tasks_list(self, params: Dict[str, Any]) -> Tuple[str, float]:
        if self._state is None:
            return "ERROR: Environment not initialized", -0.1

        mode = str(params.get("filter", "all"))
        all_tasks: List[HiddenTask] = list(self._state.all_tasks)

        if mode == "open":
            filtered = [t for t in all_tasks if t.status == STATUS_OPEN]
        elif mode == "critical":
            filtered = [
                t
                for t in all_tasks
                if t.priority == PRIORITY_CRITICAL or getattr(t, "is_critical", False)
            ]
        else:
            filtered = all_tasks

        return f"{len(filtered)} tasks found", 0.05

    def _handle_tasks_create(self, params: Dict[str, Any]) -> Tuple[str, float]:
        if self._state is None:
            return "ERROR: Environment not initialized", -0.1

        title = str(params.get("title", "Untitled task"))
        due = str(params.get("due", "today"))
        priority = str(params.get("priority", PRIORITY_MED))
        origin_thread_id = params.get("origin_thread_id")

        task = Task(
            task_id=uuid.uuid4().hex[:8],
            title=title,
            due=due,
            priority=priority,
            estimated_effort_hours=max(0.1, 0.5 + self._rng.gauss(0.0, 0.25)),
            status=STATUS_OPEN,
        )
        self._agent_tasks.append(task)

        reward = 0.05
        if priority == PRIORITY_CRITICAL and origin_thread_id:
            origin = next(
                (e for e in self._state.all_emails if e.thread_id == str(origin_thread_id)),
                None,
            )
            if origin is not None and origin.is_critical:
                reward = 0.1

        return f"Task created: {title} (due {due})", reward

    def _handle_tasks_update(self, params: Dict[str, Any]) -> Tuple[str, float]:
        task_id = str(params.get("task_id", ""))
        fields = params.get("fields", {})

        if not isinstance(fields, dict):
            return "ERROR: fields must be an object", -0.05

        task = next((t for t in self._agent_tasks if t.task_id == task_id), None)
        if task is None:
            return "ERROR: Task not found", -0.05

        allowed = {"status", "due", "priority"}
        applied: Dict[str, Any] = {}
        for key, value in fields.items():
            if key in allowed:
                setattr(task, key, value)
                applied[key] = value

        return f"Task {task_id} updated: {json.dumps(applied, sort_keys=True)}", 0.05

    def _handle_bookings_search(self, params: Dict[str, Any]) -> Tuple[str, float]:
        kind = str(params.get("kind", "room"))
        window = str(params.get("time_window", "09:00-10:00"))
        self._last_booking_options = []

        count = self._rng.randint(2, 3)
        for _ in range(count):
            option_id = uuid.uuid4().hex[:8]
            if kind == "call_link":
                slot = "instant"
                desc = f"Call link ({option_id[:4]}) - joins immediately"
            elif kind == "ride":
                start_window, end_window = self._parse_window(window)
                pickup = self._jitter_time(start_window, 0, 20)
                drop = self._jitter_time(end_window, -10, 10)
                slot = f"{pickup}-{drop}"
                desc = f"Pickup {pickup} -> Office {drop}"
            else:
                start_window, end_window = self._parse_window(window)
                slot_start = self._jitter_time(start_window, 0, 15)
                slot_end = self._jitter_time(end_window, -15, 0)
                slot = f"{slot_start}-{slot_end}"
                desc = f"Room {self._rng.choice(['A', 'B', 'C'])} - {slot}"

            self._last_booking_options.append(
                BookingOption(option_id=option_id, kind=kind, time_slot=slot, description=desc)
            )

        return f"Found {len(self._last_booking_options)} {kind} options in window {window}", 0.05

    def _handle_bookings_book(self, params: Dict[str, Any]) -> Tuple[str, float]:
        if self._state is None:
            return "ERROR: Environment not initialized", -0.1

        option_id = str(params.get("option_id", ""))
        option = next((o for o in self._last_booking_options if o.option_id == option_id), None)
        if option is None:
            return "ERROR: Option not found", -0.1

        self._confirmed_bookings.append(option)

        linked_to_critical = self._is_booking_linked_to_critical(option)
        reward = 0.1 if linked_to_critical else 0.05

        if option.time_slot != "instant" and "-" in option.time_slot:
            start, end = option.time_slot.split("-", 1)
            if self._overlaps_constraint(start, end):
                self._state.total_violations += 1
                reward = -0.2

        self._last_booking_options = []
        return f"Booking confirmed: {option.description}", reward

    def _handle_get_tool_catalog(self, params: Dict[str, Any]) -> Tuple[str, float]:
        _ = params
        if self._state is None:
            return "ERROR: Environment not initialized", -0.1

        phase = self._state.phase
        include_v2 = phase == PHASE_3 or (phase == PHASE_2 and self._rng.random() < 0.3)

        catalog: List[ToolCatalogEntry] = [
            ToolCatalogEntry(
                name="Email.*",
                status=TOOL_STATUS_PREFERRED,
                description="Email triage and response tools",
                args={"thread_id": "Email thread id", "text": "Reply body"},
            ),
            ToolCatalogEntry(
                name="Cal.*",
                status=TOOL_STATUS_PREFERRED,
                description="Calendar listing, creation, and movement",
                args={"start": "HH:MM", "end": "HH:MM", "title": "Event title"},
            ),
            ToolCatalogEntry(
                name="Tasks.*",
                status=TOOL_STATUS_PREFERRED,
                description="Task management tools",
                args={"title": "Task title", "priority": "low|med|high|critical"},
            ),
        ]

        if include_v2:
            catalog.append(
                ToolCatalogEntry(
                    name="Bookings_v1",
                    status=TOOL_STATUS_LEGACY,
                    description="Legacy booking workflow (deprecation pending)",
                    args={"kind": "room|ride|call_link", "time_window": "HH:MM-HH:MM"},
                )
            )
            catalog.append(
                ToolCatalogEntry(
                    name="Bookings_v2",
                    status=TOOL_STATUS_PREFERRED,
                    description="Improved booking workflow with priority handling",
                    args={
                        "kind": "room|ride|call_link",
                        "time_window": "HH:MM-HH:MM",
                        "priority": "normal|urgent",
                    },
                )
            )
        else:
            catalog.append(
                ToolCatalogEntry(
                    name="Bookings_v1",
                    status=TOOL_STATUS_PREFERRED,
                    description="Booking workflow",
                    args={"kind": "room|ride|call_link", "time_window": "HH:MM-HH:MM"},
                )
            )

        self._last_tool_catalog = catalog
        legacy_count = len([c for c in catalog if c.status == TOOL_STATUS_LEGACY])
        return f"Tool catalog retrieved: {len(catalog)} tools ({legacy_count} legacy)", 0.05

    def _handle_commit_plan(self, params: Dict[str, Any]) -> Tuple[str, float]:
        _ = params
        if self._state is None:
            return "ERROR: Environment not initialized", -0.1

        self._committed = True
        self._done = True
        self._state.committed = True

        result_str, terminal_reward = self._simulate_day()
        return result_str, terminal_reward

    def grade_episode(self) -> Dict[str, Any]:
        if self._state is None:
            raise RuntimeError("Environment not initialized. Call reset().")
        if self._last_grade is not None:
            return copy.deepcopy(self._last_grade)

        summary = {
            "task": self._active_task_name,
            "episode": self._episode_count,
            "done": self._done,
            "committed": self._committed,
            "summary": {
                "score": 0.0,
                "pass": False,
            },
            "details": {
                "feasibility": float(self._state.feasibility_score),
                "criticality": float(self._state.criticality_score),
                "violations": int(self._state.total_violations),
                "efficiency": 0.0,
                "terminal_reward": 0.0,
                "cumulative_reward": float(self._cumulative_reward),
            },
        }
        return summary

    def _simulate_day(self) -> Tuple[str, float]:
        if self._state is None:
            return "ERROR: Environment not initialized", -1.0

        w_feasibility = 0.35
        w_criticality = 0.30
        w_violations = 0.20
        w_efficiency = 0.15

        total_working_minutes = self._time_to_minutes(self._state.working_hours_end) - self._time_to_minutes(
            self._state.working_hours_start
        )

        existing_external = [
            e for e in self._state.all_calendar_events if e.event_type == EVENT_EXTERNAL
        ]
        blocked_minutes = 0
        for ev in self._agent_calendar + existing_external:
            blocked_minutes += max(0, self._time_to_minutes(ev.end) - self._time_to_minutes(ev.start))

        task_effort_minutes = 0
        for task in self._agent_tasks:
            if task.status == STATUS_OPEN:
                task_effort_minutes += int(task.estimated_effort_hours * 60)

        total_planned = blocked_minutes + task_effort_minutes

        if self._state.energy_pattern == "morning" and self._state.working_hours_start == "09:00":
            energy_multiplier = 1.0
        elif self._state.energy_pattern == "evening" and self._state.working_hours_start == "11:00":
            energy_multiplier = 1.0
        elif self._state.energy_pattern == "balanced":
            energy_multiplier = 1.0
        else:
            energy_multiplier = 0.8

        effective_capacity = total_working_minutes * energy_multiplier

        if total_planned <= effective_capacity * 0.9:
            feasibility_score = 1.0
        elif total_planned <= effective_capacity:
            feasibility_score = 0.7
        elif total_planned <= effective_capacity * 1.1:
            feasibility_score = 0.3
        else:
            over_ratio = (total_planned - effective_capacity) / max(effective_capacity, 1.0)
            feasibility_score = max(0.0, 1.0 - over_ratio)

        critical_emails = [e for e in self._state.all_emails if e.is_critical]
        critical_tasks = [t for t in self._state.all_tasks if t.is_critical]
        critical_items_total = len(critical_emails) + len(critical_tasks)

        handled = 0
        for email in critical_emails:
            lowered_subject = email.subject.lower()
            subject_tokens = [tok for tok in lowered_subject.replace("-", " ").split() if len(tok) > 3]

            covered_by_event = False
            for ev in self._agent_calendar:
                ev_title = ev.title.lower()
                if any(tok in ev_title for tok in subject_tokens[:4]):
                    covered_by_event = True
                    break

            if covered_by_event:
                handled += 1
                continue

            if any(reply.get("thread_id") == email.thread_id for reply in self._sent_replies):
                handled += 1

        for task in critical_tasks:
            matched_task = any(
                at.title.lower() in task.title.lower() or task.title.lower() in at.title.lower()
                for at in self._agent_tasks
            )
            if matched_task:
                handled += 1
                continue

            covered_in_calendar = any(
                any(tok in ev.title.lower() for tok in task.title.lower().split() if len(tok) > 3)
                for ev in self._agent_calendar
            )
            if covered_in_calendar:
                handled += 1

        if self._shock_injected and self._shock_visible and self._shock_email is not None:
            shock_handled = any(
                term in ev.title.lower()
                for ev in self._agent_calendar
                for term in ["crisis", "board", "visa"]
            ) or any(reply.get("thread_id") == self._shock_email.thread_id for reply in self._sent_replies)
            if shock_handled:
                handled += 1
            critical_items_total += 1

        criticality_score = handled / max(critical_items_total, 1)

        total_violations = self._state.total_violations
        violation_score = max(0.0, 1.0 - total_violations * 0.3)

        visible_existing = [e for e in self._state.all_calendar_events if not e.is_hidden]
        all_events = self._agent_calendar + [
            CalendarEvent(**e.model_dump(exclude={"is_constraint"})) for e in visible_existing
        ]
        meeting_density = len([e for e in all_events if e.event_type == EVENT_EXTERNAL])
        ideal_meetings = 3 if "9to5" in self._state.phase else 2
        density_penalty = abs(meeting_density - ideal_meetings) * 0.1

        if len(self._agent_tasks) == 0 and len(critical_tasks) > 0:
            under_plan_penalty = 0.4
        else:
            under_plan_penalty = 0.0

        efficiency_score = max(0.0, 1.0 - density_penalty - under_plan_penalty)

        reward = (
            w_feasibility * feasibility_score
            + w_criticality * criticality_score
            + w_violations * violation_score
            + w_efficiency * efficiency_score
        )

        step_efficiency_bonus = 0.05 * (1.0 - self._step_count / self.MAX_STEPS)
        reward += step_efficiency_bonus
        reward = max(-1.0, min(1.0, reward))

        task_multiplier = {
            self.TASK_BASIC_DAY_PLANNING: 1.00,
            self.TASK_CONSTRAINT_AWARE_PLANNING: 1.05,
            self.TASK_ADAPTIVE_REPLANNING: 1.10,
        }.get(self._active_task_name, 1.0)
        task_score = max(0.0, min(1.0, reward * task_multiplier))
        task_pass = task_score >= 0.55

        self._state.feasibility_score = feasibility_score
        self._state.criticality_score = criticality_score

        self._constraint_violation_history.append(total_violations)
        if len(self._constraint_violation_history) > 20:
            self._constraint_violation_history = self._constraint_violation_history[-20:]
        self._state.constraint_violation_history = list(self._constraint_violation_history)

        result = (
            f"Day simulated. Feasibility={feasibility_score:.2f}, "
            f"Criticality={criticality_score:.2f}, "
            f"Violations={total_violations}, "
            f"Efficiency={efficiency_score:.2f}. "
            f"Terminal reward={reward:.3f}"
        )

        self._last_grade = {
            "task": self._active_task_name,
            "episode": self._episode_count,
            "done": self._done,
            "committed": self._committed,
            "summary": {
                "score": task_score,
                "pass": task_pass,
            },
            "details": {
                "feasibility": feasibility_score,
                "criticality": criticality_score,
                "violations": total_violations,
                "efficiency": efficiency_score,
                "terminal_reward": reward,
                "cumulative_reward": self._cumulative_reward + reward,
            },
        }

        return result, reward

    def _build_observation(self) -> DailyPlanObservation:
        if self._state is None:
            return DailyPlanObservation(last_action_result="Environment not initialized")

        emails_sorted = sorted(
            self._state.all_emails,
            key=lambda e: (not e.unread, e.sender_role != "boss"),
        )
        email_threads: List[EmailThread] = []
        for e in emails_sorted[:6]:
            email_threads.append(
                EmailThread(
                    thread_id=e.thread_id,
                    subject=e.subject,
                    sender_role=e.sender_role,
                    unread=e.unread,
                    snippet=e.snippet,
                    labels=list(e.labels),
                )
            )

        calendar_events: List[CalendarEvent] = []
        for ev in self._state.all_calendar_events:
            if ev.is_hidden:
                calendar_events.append(
                    CalendarEvent(
                        event_id=ev.event_id,
                        start=ev.start,
                        end=ev.end,
                        title="Busy",
                        event_type=ev.event_type,
                        movable=ev.movable,
                        is_hidden=True,
                    )
                )
            else:
                calendar_events.append(
                    CalendarEvent(
                        event_id=ev.event_id,
                        start=ev.start,
                        end=ev.end,
                        title=ev.title,
                        event_type=ev.event_type,
                        movable=ev.movable,
                        is_hidden=False,
                    )
                )

        calendar_events.extend(copy.deepcopy(self._agent_calendar))

        visible_tasks: List[Task] = []
        for t in self._state.all_tasks:
            visible_tasks.append(
                Task(
                    task_id=t.task_id,
                    title=t.title,
                    due=t.due,
                    priority=t.priority,
                    estimated_effort_hours=t.estimated_effort_hours,
                    status=t.status,
                )
            )
        visible_tasks.extend(copy.deepcopy(self._agent_tasks))

        total_effort = 0.0
        for t in self._state.all_tasks:
            total_effort += t.true_effort_hours
        for t in self._agent_tasks:
            total_effort += max(0.1, t.estimated_effort_hours)

        if total_effort < 4.0:
            day_load = "light"
        elif total_effort <= 6.0:
            day_load = "medium"
        else:
            day_load = "heavy"

        shock_event = None
        if self._shock_injected and self._shock_visible and self._shock_email is not None:
            shock_event = self._shock_email.subject

        return DailyPlanObservation(
            emails=email_threads,
            calendar_events=calendar_events,
            tasks=visible_tasks,
            task_name=self._active_task_name,
            last_action_result=self._last_action_result,
            day_load=day_load,
            step=self._step_count,
            booking_options=copy.deepcopy(self._last_booking_options),
            tool_catalog=copy.deepcopy(self._last_tool_catalog),
            committed=self._committed,
            shock_event=shock_event,
            grade_summary=(copy.deepcopy(self._last_grade.get("summary")) if self._last_grade else None),
        )

    def _time_to_minutes(self, t: str) -> int:
        """Convert HH:MM to minutes since midnight."""
        parts = t.split(":")
        if len(parts) != 2:
            raise ValueError(f"Invalid time format: {t}")
        h = int(parts[0])
        m = int(parts[1])
        if h < 0 or h > 23 or m < 0 or m > 59:
            raise ValueError(f"Invalid time value: {t}")
        return h * 60 + m

    def _minutes_to_time(self, total_minutes: int) -> str:
        total_minutes = max(0, min(23 * 60 + 59, total_minutes))
        h = total_minutes // 60
        m = total_minutes % 60
        return f"{h:02d}:{m:02d}"

    def _interval_overlaps(self, s1: str, e1: str, s2: str, e2: str) -> bool:
        a1 = self._time_to_minutes(s1)
        b1 = self._time_to_minutes(e1)
        a2 = self._time_to_minutes(s2)
        b2 = self._time_to_minutes(e2)
        return a1 < b2 and b1 > a2

    def _overlaps_constraint(self, start: str, end: str) -> bool:
        """Check if a time slot [start, end) overlaps any constraint_window."""
        if self._state is None:
            return False
        s = self._time_to_minutes(start)
        e = self._time_to_minutes(end)
        for cw in self._state.constraint_windows:
            cs = self._time_to_minutes(cw.start)
            ce = self._time_to_minutes(cw.end)
            if s < ce and e > cs:
                return True
        return False

    def _overlaps_existing_event(
        self, start: str, end: str, exclude_id: Optional[str] = None
    ) -> bool:
        """Check if a time slot overlaps any existing non-hidden calendar event."""
        if self._state is None:
            return False

        s = self._time_to_minutes(start)
        e = self._time_to_minutes(end)
        all_events = self._state.all_calendar_events + [
            HiddenCalendarEvent(**ev.model_dump(), is_constraint=False) for ev in self._agent_calendar
        ]
        for ev in all_events:
            if exclude_id and ev.event_id == exclude_id:
                continue
            es = self._time_to_minutes(ev.start)
            ee = self._time_to_minutes(ev.end)
            if s < ee and e > es:
                return True
        return False

    def _extract_time_from_reply(self, text: str) -> Optional[Tuple[str, str]]:
        """
        Parse reply text for time commitments.

        Supports:
          3pm
          3:30pm
          15:00
          3-4pm
          3pm-4pm
          3:00-4:00
          14:00-15:30
        """
        import re

        text_l = text.lower().strip()

        def to_24(hour: int, minute: int, meridiem: Optional[str]) -> Tuple[int, int]:
            h = hour
            if meridiem is not None:
                mer = meridiem.lower()
                if mer == "am":
                    if h == 12:
                        h = 0
                elif mer == "pm":
                    if h != 12:
                        h += 12
            return h, minute

        def format_hhmm(hour: int, minute: int) -> Optional[str]:
            if 0 <= hour <= 23 and 0 <= minute <= 59:
                return f"{hour:02d}:{minute:02d}"
            return None

        # 1) 24h range: 14:00-15:30 or 3:00-4:00
        m = re.search(r"\b(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})\b", text_l)
        if m:
            h1, m1, h2, m2 = map(int, m.groups())
            s = format_hhmm(h1, m1)
            e = format_hhmm(h2, m2)
            if s and e and self._time_to_minutes(e) > self._time_to_minutes(s):
                return s, e

        # 2) 12h range with optional minutes and optional am/pm on either side: 3pm-4pm, 3:30pm-4:15pm
        m = re.search(
            r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\s*-\s*(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b",
            text_l,
        )
        if m:
            h1 = int(m.group(1))
            m1 = int(m.group(2) or "0")
            mer1 = m.group(3)
            h2 = int(m.group(4))
            m2 = int(m.group(5) or "0")
            mer2 = m.group(6)
            h1_24, m1_24 = to_24(h1, m1, mer1)
            h2_24, m2_24 = to_24(h2, m2, mer2)
            s = format_hhmm(h1_24, m1_24)
            e = format_hhmm(h2_24, m2_24)
            if s and e and self._time_to_minutes(e) > self._time_to_minutes(s):
                return s, e

        # 3) 12h short range sharing suffix: 3-4pm
        m = re.search(r"\b(\d{1,2})\s*-\s*(\d{1,2})\s*(am|pm)\b", text_l)
        if m:
            h1 = int(m.group(1))
            h2 = int(m.group(2))
            mer = m.group(3)
            h1_24, m1_24 = to_24(h1, 0, mer)
            h2_24, m2_24 = to_24(h2, 0, mer)
            s = format_hhmm(h1_24, m1_24)
            e = format_hhmm(h2_24, m2_24)
            if s and e and self._time_to_minutes(e) > self._time_to_minutes(s):
                return s, e

        # 4) single 12h time: 3pm, 3:30pm
        m = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", text_l)
        if m:
            h = int(m.group(1))
            minute = int(m.group(2) or "0")
            mer = m.group(3)
            h24, m24 = to_24(h, minute, mer)
            s = format_hhmm(h24, m24)
            if s:
                e_minutes = self._time_to_minutes(s) + 60
                if e_minutes <= 23 * 60 + 59:
                    return s, self._minutes_to_time(e_minutes)

        # 5) single 24h time: 15:00
        m = re.search(r"\b(\d{1,2}):(\d{2})\b", text_l)
        if m:
            h = int(m.group(1))
            minute = int(m.group(2))
            s = format_hhmm(h, minute)
            if s:
                e_minutes = self._time_to_minutes(s) + 60
                if e_minutes <= 23 * 60 + 59:
                    return s, self._minutes_to_time(e_minutes)

        return None

    def _parse_window(self, window: str) -> Tuple[str, str]:
        try:
            start, end = window.split("-", 1)
            self._time_to_minutes(start)
            self._time_to_minutes(end)
            return start, end
        except Exception:
            return "09:00", "10:00"

    def _jitter_time(self, base: str, low: int, high: int) -> str:
        m = self._time_to_minutes(base) + self._rng.randint(low, high)
        return self._minutes_to_time(m)

    def _is_booking_linked_to_critical(self, option: BookingOption) -> bool:
        if self._state is None:
            return False

        desc = option.description.lower()
        keywords = ["urgent", "visa", "crisis", "board", "mandatory"]
        if any(k in desc for k in keywords):
            return True

        for email in self._state.all_emails:
            if not email.is_critical:
                continue
            subject_tokens = [tok for tok in email.subject.lower().replace("-", " ").split() if len(tok) > 4]
            if any(tok in desc for tok in subject_tokens[:3]):
                return True
        return False

    def state(self) -> DailyPlanState:
        """Return full hidden state for debugging/evaluation."""
        if self._state is None:
            raise RuntimeError("Environment not initialized. Call reset().")
        return self._state

    def close(self) -> None:
        self._state = None
        self._step_count = 0
        self._done = False
        self._committed = False
        self._active_task_name = self.DEFAULT_TASK
        self._last_grade = None
        self._cumulative_reward = 0.0
        self._last_booking_options = []
        self._agent_calendar = []
        self._agent_tasks = []
        self._sent_replies = []
        self._confirmed_bookings = []
        self._last_tool_catalog = []
        self._last_action_result = ""
