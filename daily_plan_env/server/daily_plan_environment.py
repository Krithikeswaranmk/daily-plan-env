from __future__ import annotations

import random
import uuid
from typing import Optional

from daily_plan_env.models import (
    BookingOption,
    CalendarEvent,
    DailyPlanAction,
    DailyPlanObservation,
    DailyPlanState,
    EmailItem,
    TaskItem,
)

SHOCK_EVENTS = [
    "Production outage alert: service degraded since 09:30",
    "Unexpected client call scheduled at 14:00 - prep needed",
    "Team lead is OOO - you are leading afternoon standup",
    "Critical deployment blocked: awaiting your sign-off",
    "Board meeting moved to 15:00 - agenda needs updating",
]

EMAIL_TEMPLATES = [
    {
        "sender_role": "manager",
        "subject": "Q2 roadmap review - URGENT response needed",
        "labels": [],
        "unread": True,
        "body_preview": "Need your confirmation before noon.",
    },
    {
        "sender_role": "client",
        "subject": "Contract renewal - please confirm by EOD",
        "labels": [],
        "unread": True,
        "body_preview": "Please share latest terms and timeline.",
    },
    {
        "sender_role": "colleague",
        "subject": "Lunch Thursday?",
        "labels": [],
        "unread": True,
        "body_preview": "Are you free around 13:00?",
    },
    {
        "sender_role": "system",
        "subject": "CI/CD pipeline failed on main branch",
        "labels": [],
        "unread": True,
        "body_preview": "Failure in deploy stage with non-zero exit code.",
    },
    {
        "sender_role": "manager",
        "subject": "Budget approval required for Q3",
        "labels": [],
        "unread": True,
        "body_preview": "Need your sign-off to unblock procurement.",
    },
    {
        "sender_role": "client",
        "subject": "Feature request: export to PDF",
        "labels": [],
        "unread": False,
        "body_preview": "Customer asks for downloadable report support.",
    },
    {
        "sender_role": "colleague",
        "subject": "Slides for Friday presentation",
        "labels": [],
        "unread": True,
        "body_preview": "Please review deck and share edits.",
    },
    {
        "sender_role": "system",
        "subject": "Security scan completed - 2 medium findings",
        "labels": [],
        "unread": True,
        "body_preview": "Issues found in dependency vulnerability report.",
    },
]

TASK_TEMPLATES = [
    {
        "title": "Review and merge PR #447",
        "priority": "critical",
        "due": "today",
        "estimated_effort_hours": 1.5,
    },
    {
        "title": "Prepare Q2 board deck",
        "priority": "high",
        "due": "today",
        "estimated_effort_hours": 3.0,
    },
    {
        "title": "Reply to client contract email",
        "priority": "high",
        "due": "today",
        "estimated_effort_hours": 0.5,
    },
    {
        "title": "Update project tracker",
        "priority": "med",
        "due": "today",
        "estimated_effort_hours": 0.5,
    },
    {
        "title": "Code review for teammate",
        "priority": "med",
        "due": "tomorrow",
        "estimated_effort_hours": 1.0,
    },
    {
        "title": "Write unit tests for auth module",
        "priority": "med",
        "due": "tomorrow",
        "estimated_effort_hours": 2.0,
    },
    {
        "title": "Clean up old Slack channels",
        "priority": "low",
        "due": "tomorrow",
        "estimated_effort_hours": 0.25,
    },
    {
        "title": "Update personal OKRs",
        "priority": "low",
        "due": "tomorrow",
        "estimated_effort_hours": 0.5,
    },
]

CAL_TEMPLATES = [
    {
        "start": "09:00",
        "end": "09:30",
        "title": "Daily standup",
        "event_type": "work",
        "movable": False,
    },
    {
        "start": "10:00",
        "end": "12:00",
        "title": "Deep work block",
        "event_type": "focus",
        "movable": True,
    },
    {
        "start": "13:00",
        "end": "14:00",
        "title": "Lunch / break",
        "event_type": "focus",
        "movable": True,
    },
    {
        "start": "14:00",
        "end": "15:00",
        "title": "1:1 with manager",
        "event_type": "external",
        "movable": False,
    },
    {
        "start": "15:00",
        "end": "16:00",
        "title": "Team retrospective",
        "event_type": "work",
        "movable": False,
    },
    {
        "start": "16:00",
        "end": "17:00",
        "title": "Focus block - wrap up",
        "event_type": "focus",
        "movable": True,
    },
]


class DailyPlanEnvironment:
    TASKS = {
        "basic_day_planning": {
            "task_id": "basic_day_planning",
            "name": "Basic Day Planning",
            "difficulty": "easy",
            "description": "Build a feasible plan with no shock event.",
            "max_steps": 12,
            "has_grader": True,
            "supports_grading": True,
            "grader": "/grade/basic_day_planning",
            "grader_method": "GET",
            "score_range": [0.05, 0.95],
            "min_score": 0.05,
            "max_score": 0.95,
        },
        "constraint_aware_planning": {
            "task_id": "constraint_aware_planning",
            "name": "Constraint-Aware Planning",
            "difficulty": "medium",
            "description": "Avoid protected windows and handle critical items.",
            "max_steps": 16,
            "has_grader": True,
            "supports_grading": True,
            "grader": "/grade/constraint_aware_planning",
            "grader_method": "GET",
            "score_range": [0.05, 0.95],
            "min_score": 0.05,
            "max_score": 0.95,
        },
        "adaptive_replanning": {
            "task_id": "adaptive_replanning",
            "name": "Adaptive Replanning",
            "difficulty": "hard",
            "description": "Handle a guaranteed mid-episode shock event.",
            "max_steps": 20,
            "has_grader": True,
            "supports_grading": True,
            "grader": "/grade/adaptive_replanning",
            "grader_method": "GET",
            "score_range": [0.05, 0.95],
            "min_score": 0.05,
            "max_score": 0.95,
        },
    }
    DEFAULT_TASK = "adaptive_replanning"

    def __init__(self, task_name: str = DEFAULT_TASK):
        if task_name not in self.TASKS:
            task_name = self.DEFAULT_TASK
        self._task_name = task_name
        self._state: Optional[DailyPlanState] = None
        self._emails: list[EmailItem] = []
        self._calendar: list[CalendarEvent] = []
        self._tasks: list[TaskItem] = []
        self._bookings: list[BookingOption] = []
        self._shock_event: Optional[str] = None
        self._shock_revealed: bool = False
        self._shock_step: Optional[int] = None
        self._shock_handled: bool = False
        self._accumulated_reward: float = 0.0
        self._critical_tasks_done: int = 0
        self._emails_triaged: int = 0
        self._bookings_made: int = 0
        self._labeled_threads: set[str] = set()
        self._replied_threads: set[str] = set()
        self._critical_email_ids: set[str] = set()
        self._constraint_windows: list[tuple[str, str]] = []
        self._committed: bool = False
        self._last_grade: float = 0.0
        self._catalog = [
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
            "Env.get_tool_catalog",
            "Env.commit_plan",
        ]

    @staticmethod
    def _to_minutes(hhmm: str) -> int:
        h, m = hhmm.split(":")
        return int(h) * 60 + int(m)

    def _window_overlap(self, start: str, end: str) -> bool:
        s = self._to_minutes(start)
        e = self._to_minutes(end)
        for ws, we in self._constraint_windows:
            wsm = self._to_minutes(ws)
            wem = self._to_minutes(we)
            if s < wem and e > wsm:
                return True
        return False

    def _noisy_tasks(self) -> list[TaskItem]:
        noisy = []
        for t in self._tasks:
            data = t.model_dump()
            data["estimated_effort_hours"] = round(
                max(0.1, t.estimated_effort_hours * random.uniform(0.8, 1.2)), 1
            )
            noisy.append(TaskItem(**data))
        return noisy

    def _partial_emails(self) -> list[EmailItem]:
        return [
            EmailItem(
                thread_id=e.thread_id,
                subject=e.subject,
                sender_role=e.sender_role,
                labels=list(e.labels),
                unread=e.unread,
                body_preview=None,
            )
            for e in self._emails
        ]

    def _has_calendar_conflicts(self) -> bool:
        starts = [e.start for e in self._calendar]
        return len(starts) != len(set(starts))

    def _refresh_booking_availability(self) -> None:
        for booking in self._bookings:
            if random.random() < 0.2:
                booking.available = not booking.available

    def _task_config(self, task_name: str) -> tuple[int, int, int, bool, list[tuple[str, str]], str]:
        if task_name == "basic_day_planning":
            return 5, 3, 1, False, [("12:30", "13:30")], "light"
        if task_name == "constraint_aware_planning":
            return 6, 4, 2, False, [("12:30", "13:30"), ("19:30", "21:00")], "medium"
        return 7, 5, random.randint(2, 3), True, [("12:00", "13:00"), ("17:30", "19:00")], "heavy"

    async def reset(self, task: Optional[str] = None) -> tuple[DailyPlanObservation, dict]:
        if task and task in self.TASKS:
            self._task_name = task
        elif task and task not in self.TASKS:
            self._task_name = self.DEFAULT_TASK

        episode_id = str(uuid.uuid4())[:8]
        self._accumulated_reward = 0.0
        self._critical_tasks_done = 0
        self._emails_triaged = 0
        self._bookings_made = 0
        self._labeled_threads = set()
        self._replied_threads = set()
        self._shock_revealed = False
        self._shock_handled = False
        self._committed = False
        self._last_grade = 0.0

        n_emails, n_tasks, n_critical_emails, shock_always, windows, day_load = self._task_config(self._task_name)
        self._constraint_windows = windows

        selected_emails = random.sample(EMAIL_TEMPLATES, n_emails)
        self._emails = [
            EmailItem(thread_id=f"t{i:03d}", **{k: v for k, v in e.items()})
            for i, e in enumerate(selected_emails)
        ]

        critical_candidates = [e.thread_id for e in self._emails if e.sender_role in {"manager", "client"}]
        if len(critical_candidates) < n_critical_emails:
            critical_candidates = [e.thread_id for e in self._emails]
        self._critical_email_ids = set(random.sample(critical_candidates, k=min(n_critical_emails, len(critical_candidates))))

        cal_count = {"light": 2, "medium": 4, "heavy": 6}[day_load]
        self._calendar = [
            CalendarEvent(event_id=f"e{i:03d}", tags=[], **{k: v for k, v in c.items()})
            for i, c in enumerate(CAL_TEMPLATES[:cal_count])
        ]

        selected_tasks = random.sample(TASK_TEMPLATES, n_tasks)
        self._tasks = []
        for i, t in enumerate(selected_tasks):
            if self._task_name == "basic_day_planning":
                priority = ["high", "med", "low"][i % 3]
            elif self._task_name == "constraint_aware_planning" and i == 0:
                priority = "critical"
            else:
                priority = t["priority"]
            self._tasks.append(
                TaskItem(
                    task_id=f"tk{i:03d}",
                    status="open",
                    estimated_effort_hours=round(t["estimated_effort_hours"] * random.uniform(0.8, 1.2), 1),
                    priority=priority,
                    due=t["due"],
                    title=t["title"],
                )
            )

        self._bookings = [
            BookingOption(option_id="b001", kind="room", time_window="10:00-11:00", available=True),
            BookingOption(option_id="b002", kind="call_link", time_window="14:00-15:00", available=True),
            BookingOption(option_id="b003", kind="ride", time_window="18:00-19:00", available=True),
            BookingOption(option_id="b004", kind="room", time_window="15:00-16:00", available=random.choice([True, False])),
        ]

        if shock_always:
            self._shock_event = random.choice(SHOCK_EVENTS)
            self._shock_step = random.randint(4, min(10, self.TASKS[self._task_name]["max_steps"] - 4))
        else:
            self._shock_event = None
            self._shock_step = None

        self._state = DailyPlanState(
            episode_id=episode_id,
            step_count=0,
            max_steps=self.TASKS[self._task_name]["max_steps"],
            done=False,
            score=0.0,
            day_load=day_load,
        )

        obs = DailyPlanObservation(
            emails=self._partial_emails(),
            calendar_events=self._calendar,
            tasks=self._noisy_tasks(),
            booking_options=[],
            last_action_result=f"Episode started. Task: {self._task_name}",
            committed=False,
            step=0,
            day_load=day_load,
            shock_event=None,
            tool_catalog=[],
        )
        info = {
            "episode_id": episode_id,
            "task": self._task_name,
            "task_difficulty": self.TASKS[self._task_name]["difficulty"],
        }
        return obs, info

    def grade_episode(self) -> float:
        """
        Returns task score strictly in (0.0, 1.0) — never exactly 0.0 or 1.0.
        The validator requires: score > 0.0 AND score < 1.0.
        We guarantee this by:
          - Adding a base score of 0.05 so the minimum is always > 0
          - Capping at 0.95 so the maximum is always < 1
          - This is done AFTER all grading logic, as a final clamp
        """
        if self._state is None:
            # Return a safe non-zero value even before reset
            return 0.05

        # -- Core grading metrics -------------------------------------------------
        feasibility = 1.0 if not self._has_calendar_conflicts() else 0.5

        handled_critical_emails = 0
        for tid in self._critical_email_ids:
            if tid in self._labeled_threads or tid in self._replied_threads:
                handled_critical_emails += 1
        criticality = handled_critical_emails / max(1, len(self._critical_email_ids))

        violation_count = 0
        for ev in self._calendar:
            if self._window_overlap(ev.start, ev.end):
                violation_count += 1
        no_violations = max(0.0, 1.0 - 0.35 * violation_count)

        # has_plan: 1.0 if agent has done any planning (calendar or tasks exist)
        has_plan = 1.0 if (len(self._calendar) > 0 or len(self._tasks) > 0) else 0.0

        shock_handled = 1.0 if (self._shock_event and self._shock_handled) else 0.0

        # -- Per-task scoring formula ---------------------------------------------
        if self._task_name == "basic_day_planning":
            raw = 0.5 * feasibility + 0.3 * criticality + 0.1 * has_plan + 0.1 * no_violations
        elif self._task_name == "constraint_aware_planning":
            raw = 0.2 * feasibility + 0.45 * criticality + 0.35 * no_violations
        else:  # adaptive_replanning
            raw = (0.25 * feasibility + 0.35 * criticality +
                   0.25 * no_violations + 0.15 * shock_handled)

        # -- CRITICAL: clamp to strictly (0.05, 0.95) ----------------------------
        # Validator requires score > 0.0 AND score < 1.0.
        # We use 0.05 as the floor and 0.95 as the ceiling.
        # The base 0.05 reflects that any initialized episode has partial value.
        score = max(0.05, min(0.95, raw))

        self._last_grade = round(score, 4)
        return self._last_grade

    async def step(self, action: DailyPlanAction) -> tuple[DailyPlanObservation, float, bool, dict]:
        if self._state is None:
            raise RuntimeError("Call reset() before step()")

        self._state.step_count += 1
        step = self._state.step_count
        reward = 0.0
        done = False
        result_msg = ""
        exposed_catalog: list[str] = []

        shock = None
        if self._shock_event and self._shock_step and step >= self._shock_step:
            shock = self._shock_event
            self._shock_revealed = True

        tool = action.tool
        params = action.params

        if tool == "Email.list_recent":
            unread_only = bool(params.get("filters", {}).get("unread", False))
            items = [e for e in self._emails if e.unread] if unread_only else self._emails
            result_msg = f"Inbox: {len(items)} emails"
            reward = 0.05

        elif tool == "Email.get":
            tid = params.get("thread_id", "")
            email = next((e for e in self._emails if e.thread_id == tid), None)
            if email:
                email.unread = False
                result_msg = (
                    f"Email {tid}: '{email.subject}' from {email.sender_role}. "
                    f"Body: {email.body_preview or 'No preview'}"
                )
                reward = 0.03
            else:
                result_msg = f"ERROR: thread_id {tid} not found"
                reward = -0.05

        elif tool == "Email.add_label":
            tid = params.get("thread_id", "")
            label = params.get("label", "")
            email = next((e for e in self._emails if e.thread_id == tid), None)
            if email and label:
                if tid not in self._labeled_threads:
                    if label not in email.labels:
                        email.labels.append(label)
                    self._labeled_threads.add(tid)
                    self._emails_triaged += 1
                    reward = 0.05
                    if tid in self._critical_email_ids and label.upper() == "CRITICAL":
                        reward += 0.05
                    result_msg = f"Labeled {tid} as {label}"
                else:
                    result_msg = f"Already labeled {tid}"
                    reward = -0.02
            else:
                result_msg = "ERROR: invalid thread_id or label"
                reward = -0.05

        elif tool == "Email.send_reply":
            tid = params.get("thread_id", "")
            text = params.get("text", "")
            email = next((e for e in self._emails if e.thread_id == tid), None)
            if email and text:
                if tid not in self._replied_threads:
                    self._replied_threads.add(tid)
                    email.unread = False
                    if self._shock_event and any(k in text.lower() for k in ["crisis", "urgent", "shock", "outage"]):
                        self._shock_handled = True
                    reward = 0.1
                    result_msg = f"Reply sent to {tid}"
                else:
                    result_msg = f"Already replied to {tid}"
                    reward = -0.02
            else:
                result_msg = "ERROR: invalid thread_id or empty text"
                reward = -0.05

        elif tool == "Cal.list":
            result_msg = f"Calendar: {len(self._calendar)} events today"
            reward = 0.03

        elif tool == "Cal.create_event":
            start = params.get("start", "")
            end = params.get("end", "")
            title = params.get("title", "")
            tags = params.get("tags", [])
            conflict = any(e.start == start for e in self._calendar)
            if conflict:
                result_msg = f"ERROR: Slot {start}-{end} conflicts with existing event"
                reward = -0.1
            elif start and end and title:
                new_event = CalendarEvent(
                    event_id=f"e{len(self._calendar):03d}",
                    start=start,
                    end=end,
                    title=title,
                    event_type=tags[0] if tags else "work",
                    movable=True,
                    tags=tags,
                )
                self._calendar.append(new_event)
                if self._window_overlap(start, end):
                    reward = -1.5
                    result_msg = f"Event overlaps with protected time: {start}-{end}"
                else:
                    reward = 0.15
                    result_msg = f"Event created: {title} at {start}"
                if self._shock_event and any(k in title.lower() for k in ["crisis", "urgent", "outage", "emergency"]):
                    self._shock_handled = True
            else:
                result_msg = "ERROR: missing start/end/title"
                reward = -0.05

        elif tool == "Cal.move_event":
            eid = params.get("event_id", "")
            new_start = params.get("new_start", "")
            new_end = params.get("new_end", "")
            event = next((e for e in self._calendar if e.event_id == eid), None)
            if event:
                if event.movable and new_start and new_end:
                    if any(e.event_id != eid and e.start == new_start for e in self._calendar):
                        result_msg = f"ERROR: Slot {new_start}-{new_end} conflicts"
                        reward = -0.1
                    else:
                        event.start = new_start
                        event.end = new_end
                        reward = -1.5 if self._window_overlap(new_start, new_end) else 0.05
                        result_msg = f"Moved {eid} to {new_start}-{new_end}"
                elif not event.movable:
                    result_msg = f"ERROR: Event {eid} is not movable"
                    reward = -0.1
                else:
                    result_msg = "ERROR: new_start/new_end required"
                    reward = -0.05
            else:
                result_msg = f"ERROR: Event {eid} not found"
                reward = -0.05

        elif tool == "Tasks.list":
            filter_val = params.get("filter", "all")
            if filter_val == "critical":
                shown = [t for t in self._tasks if t.priority == "critical"]
            elif filter_val == "open":
                shown = [t for t in self._tasks if t.status == "open"]
            else:
                shown = self._tasks
            result_msg = f"Tasks ({filter_val}): {len(shown)} items"
            reward = 0.03

        elif tool == "Tasks.create":
            title = params.get("title", "")
            priority = params.get("priority", "med")
            due = params.get("due", "today")
            if title:
                new_task = TaskItem(
                    task_id=f"tk{len(self._tasks):03d}",
                    title=title,
                    priority=priority,
                    due=due,
                    status="open",
                    estimated_effort_hours=1.0,
                    origin_thread_id=params.get("origin_thread_id"),
                )
                self._tasks.append(new_task)
                reward = 0.1 if (new_task.origin_thread_id in self._critical_email_ids) else 0.05
                result_msg = f"Task created: {title}"
            else:
                result_msg = "ERROR: missing title"
                reward = -0.05

        elif tool == "Tasks.update":
            tid = params.get("task_id", "")
            fields = params.get("fields", {})
            task = next((t for t in self._tasks if t.task_id == tid), None)
            if task and fields:
                old_status = task.status
                for k, v in fields.items():
                    if hasattr(task, k):
                        setattr(task, k, v)
                if fields.get("status") == "done" and old_status != "done":
                    if task.priority == "critical":
                        reward = 0.2
                        self._critical_tasks_done += 1
                    elif task.priority == "high":
                        reward = 0.1
                    else:
                        reward = 0.05
                    result_msg = f"Task {tid} marked done"
                else:
                    reward = 0.03
                    result_msg = f"Task {tid} updated"
            else:
                result_msg = f"ERROR: Task {tid} not found or empty fields"
                reward = -0.05

        elif tool == "Bookings.search":
            kind = params.get("kind", "")
            available = [b for b in self._bookings if b.available and (not kind or b.kind == kind)]
            result_msg = f"Found {len(available)} booking options"
            reward = 0.03

        elif tool == "Bookings.book":
            oid = params.get("option_id", "")
            booking = next((b for b in self._bookings if b.option_id == oid), None)
            if booking:
                if booking.available:
                    booking.available = False
                    self._bookings_made += 1
                    reward = 0.15
                    result_msg = f"Booked {oid} ({booking.kind})"
                else:
                    result_msg = f"ERROR: Option {oid} no longer available"
                    reward = -0.1
            else:
                result_msg = f"ERROR: Option {oid} not found"
                reward = -0.05

        elif tool == "Env.get_tool_catalog":
            exposed_catalog = list(self._catalog)
            result_msg = f"Tool catalog: {len(exposed_catalog)} tools available"
            reward = 0.02

        elif tool == "Env.commit_plan":
            terminal_reward = 0.0
            if self._critical_tasks_done >= 1:
                terminal_reward += 1.0
            if self._emails_triaged >= 3:
                terminal_reward += 0.5
            if self._bookings_made >= 1:
                terminal_reward += 0.5
            if not self._has_calendar_conflicts():
                terminal_reward += 0.3
            if self._shock_event and not self._shock_handled:
                terminal_reward -= 0.5
            reward = terminal_reward
            done = True
            self._committed = True
            self._last_grade = self.grade_episode()
            result_msg = (
                "Plan committed. Terminal reward: "
                f"{terminal_reward:.2f}. critical_done={self._critical_tasks_done}, "
                f"triaged={self._emails_triaged}, booked={self._bookings_made}"
                f" | Task score: {self._last_grade:.4f}"
            )

        else:
            result_msg = f"ERROR: Unknown tool '{tool}'"
            reward = -0.1

        self._refresh_booking_availability()
        self._accumulated_reward += reward

        obs = DailyPlanObservation(
            emails=self._partial_emails(),
            calendar_events=self._calendar,
            tasks=self._noisy_tasks(),
            booking_options=[b for b in self._bookings if b.available],
            last_action_result=result_msg,
            committed=done,
            step=step,
            day_load=self._state.day_load,
            shock_event=shock,
            tool_catalog=exposed_catalog,
        )

        if step >= self._state.max_steps:
            done = True
            obs.committed = True

        self._state.done = done
        self._state.score = self._accumulated_reward
        self._state.tasks_completed = self._critical_tasks_done
        self._state.emails_triaged = self._emails_triaged
        self._state.bookings_made = self._bookings_made
        self._state.plan_committed = done

        return obs, reward, done, {"step": step, "accumulated_reward": self._accumulated_reward}

    async def state(self) -> DailyPlanState:
        if self._state is None:
            raise RuntimeError("Call reset() before state()")
        return self._state
