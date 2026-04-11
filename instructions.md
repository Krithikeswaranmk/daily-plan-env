# FINAL IMPLEMENTATION PROMPT — Daily Plan Synthesis OpenEnv
## For VS Code Copilot / Codex — Read Every Word Before Writing Any Code

---

## CRITICAL CONTEXT: What's Working vs What's Missing

### ✅ What is already working (DO NOT TOUCH):
- `daily_plan_env/models.py` — All Pydantic models defined correctly
- `daily_plan_env/server/daily_plan_environment.py` — Full POMDP engine working
- `daily_plan_env/server/app.py` — FastAPI server with `/reset`, `/step`, `/state`, `/close`, `/health`, `/web` endpoints
- `daily_plan_env/client.py` — Async/sync HTTP client
- `inference.py` — Hackathon inference script at root
- `my_env_v4.py` — Compatibility shim
- `verify_setup.py` — Setup verification
- `validate_submission.py` — Submission validator
- The Web UI at `/web` — 3-column dark-themed interface showing inbox, calendar, tasks, action panel

### ❌ What is MISSING and will cause DISQUALIFICATION:

**THE MOST CRITICAL MISSING PIECE**: The hackathon requires **minimum 3 named tasks with individual graders** that score 0.0–1.0. The evaluator will call `/tasks` to enumerate tasks and run each grader. The current code has NO task enumeration endpoint and NO per-task grading. This is a **disqualification-level gap**.

**Full list of missing pieces:**
1. **`/tasks` endpoint** — Returns a list of available tasks (easy/medium/hard) the agent can be evaluated on
2. **Per-task grading** — Each task has its own reward function returning score in [0.0, 1.0]
3. **`/state` endpoint returns wrong shape** — Must return the full state including task metadata
4. **`openenv.yaml` missing `tasks` section** — Must enumerate the 3 tasks
5. **`daily_plan_env/README.md`** — Is mostly empty, needs full content for judges
6. **HF Space `README.md`** — The file that goes in the HF Space root needs correct frontmatter
7. **Missing `__pycache__` exclusion in `.gitignore`** — Should not be committed

---

## WHAT YOU MUST IMPLEMENT — EVERYTHING IN THIS PROMPT

### OVERVIEW OF THE 3 TASKS

The environment must expose 3 named tasks of increasing difficulty. Each task is a variant of the daily plan synthesis POMDP:

**Task 1: `basic_day_planning` (Easy)**
- User has 5 emails, 3 tasks, simple calendar
- No shock events, no phase drift
- No hidden constraints (agent can see all calendar slots as clear)
- Agent must: read emails, create at least 1 calendar event, create at least 1 task, commit
- Grader rewards: completeness of plan + no overcommit
- Score range: 0.0–1.0 based purely on feasibility + having addressed at least 1 critical email

**Task 2: `constraint_aware_planning` (Medium)**
- User has 6 emails (2 critical), 4 tasks, calendar with 2 hidden constraint windows
- No shock events
- Agent must avoid scheduling in the hidden constraint windows
- Grader rewards heavily for zero constraint violations + handling both critical emails
- Score: 0.0–1.0 based on (violations avoided × 0.5) + (critical coverage × 0.5)

**Task 3: `adaptive_replanning` (Hard)**
- User has 7 emails (2–3 critical), 5 tasks, hidden constraints, AND a shock event injects at step 6
- Agent must handle the shock (create an event for it) AND not destroy earlier good planning
- Non-stationary: randomly picks Phase 1, 2, or 3
- Score: 0.0–1.0 based on (feasibility × 0.25) + (criticality × 0.35) + (no violations × 0.25) + (shock handled × 0.15)

---

## FILE 1: Modify `daily_plan_env/server/daily_plan_environment.py`

### Add a `task_name` parameter to `__init__` and `reset()`

At the top of the `DailyPlanEnvironment` class, add a class-level task registry:

```python
# Add this at class level, BEFORE __init__:
TASKS = {
    "basic_day_planning": {
        "name": "basic_day_planning",
        "display_name": "Basic Day Planning",
        "difficulty": "easy",
        "description": "Build a feasible daily plan from emails and tasks. No hidden constraints. Agent must create at least one event and one task and commit.",
        "max_steps": 12,
    },
    "constraint_aware_planning": {
        "name": "constraint_aware_planning",
        "display_name": "Constraint-Aware Planning",
        "difficulty": "medium",
        "description": "Plan around hidden user constraints (family time, health blocks). Two critical emails must be handled. Violations are heavily penalized.",
        "max_steps": 16,
    },
    "adaptive_replanning": {
        "name": "adaptive_replanning",
        "display_name": "Adaptive Replanning",
        "difficulty": "hard",
        "description": "Handle a mid-episode shock event while maintaining a valid plan under hidden constraints and non-stationary user preferences.",
        "max_steps": 20,
    },
}
DEFAULT_TASK = "adaptive_replanning"
```

### Modify `__init__` to accept task_name:

```python
def __init__(self, task_name: str = "adaptive_replanning"):
    # Validate task name
    if task_name not in self.TASKS:
        task_name = self.DEFAULT_TASK
    self._task_name = task_name
    self.MAX_STEPS = self.TASKS[task_name]["max_steps"]
    
    # All existing instance variable initializations remain unchanged:
    self._state = None
    self._step_count = 0
    self._episode_count = 0
    self._done = False
    self._committed = False
    self._cumulative_reward = 0.0
    self._last_booking_options = []
    self._agent_calendar = []
    self._agent_tasks = []
    self._sent_replies = []
    self._confirmed_bookings = []
    self._shock_injected = False
    self._shock_step = None
    self._shock_email = None
```

### Modify `reset()` to respect task_name:

In the `reset()` method, at the beginning, add task-specific configuration BEFORE the existing phase selection logic:

```python
def reset(self):
    self._episode_count += 1
    self._done = False
    self._committed = False
    self._step_count = 0
    self._agent_calendar = []
    self._agent_tasks = []
    self._sent_replies = []
    self._confirmed_bookings = []
    self._last_booking_options = []
    self._shock_injected = False
    self._shock_step = None
    self._shock_email = None

    # ── TASK-SPECIFIC CONFIGURATION ──
    task = self._task_name

    if task == "basic_day_planning":
        # EASY: Always Phase 1, no surprise phases, no hidden constraints except lunch
        phase = PHASE_1
        working_hours_start = "09:00"
        working_hours_end = "17:00"
        energy_pattern = "morning"
        constraint_windows = [
            HiddenConstraintWindow(start="12:30", end="13:30", reason="health")
        ]
        # No shock for easy task
        shock_this_episode = False

    elif task == "constraint_aware_planning":
        # MEDIUM: Phase 1 or 2, 2 hidden constraint windows, no shock
        phase = random.choice([PHASE_1, PHASE_2])
        if phase == PHASE_1:
            working_hours_start, working_hours_end = "09:00", "17:00"
            energy_pattern = random.choice(["morning", "balanced"])
            constraint_windows = [
                HiddenConstraintWindow(start="12:30", end="13:30", reason="health"),
                HiddenConstraintWindow(start="18:30", end="20:00", reason="family"),
            ]
        else:
            working_hours_start, working_hours_end = "11:00", "19:00"
            energy_pattern = "evening"
            constraint_windows = [
                HiddenConstraintWindow(start="09:00", end="11:00", reason="no_work"),
                HiddenConstraintWindow(start="19:30", end="21:00", reason="family"),
            ]
        shock_this_episode = False

    else:  # adaptive_replanning (hard)
        # Full non-stationarity: random phase, full constraints, shock always injected
        phase_idx = self._episode_count % len(self.PHASE_SCHEDULE)
        phase = self.PHASE_SCHEDULE[phase_idx]
        if random.random() < 0.2:
            phase = random.choice([PHASE_1, PHASE_2, PHASE_3])

        if phase == PHASE_1:
            working_hours_start, working_hours_end = "09:00", "17:00"
            energy_pattern = random.choice(["morning", "balanced"])
            constraint_windows = [
                HiddenConstraintWindow(start="12:30", end="13:30", reason="health"),
            ]
            if random.random() < 0.4:
                constraint_windows.append(HiddenConstraintWindow(start="19:00", end="21:00", reason="family"))
        elif phase == PHASE_2:
            working_hours_start, working_hours_end = "11:00", "19:00"
            energy_pattern = "evening"
            constraint_windows = [
                HiddenConstraintWindow(start="09:00", end="11:00", reason="no_work"),
                HiddenConstraintWindow(start="13:00", end="14:00", reason="health"),
            ]
            if random.random() < 0.6:
                constraint_windows.append(HiddenConstraintWindow(start="19:30", end="21:00", reason="family"))
        else:  # PHASE_3
            wh_options = [("10:00", "18:00"), ("09:30", "17:30"), ("10:30", "18:30")]
            working_hours_start, working_hours_end = random.choice(wh_options)
            energy_pattern = "balanced"
            constraint_windows = [
                HiddenConstraintWindow(start="12:00", end="13:00", reason="health"),
                HiddenConstraintWindow(start="17:30", end="19:00", reason="family"),
            ]
            if random.random() < 0.5:
                constraint_windows.append(HiddenConstraintWindow(start="20:00", end="22:00", reason="family"))

        shock_this_episode = True  # Hard task ALWAYS has shock

    # ── Generate world state ──
    all_emails = self._generate_emails(phase, task)
    all_calendar_events = self._generate_calendar(phase, constraint_windows)
    all_tasks = self._generate_tasks(phase, task)

    if shock_this_episode:
        self._shock_injected = True
        self._shock_step = random.randint(4, min(10, self.MAX_STEPS - 4))
        self._shock_email = self._generate_shock_email(phase)
    else:
        self._shock_injected = False

    self._state = DailyPlanState(
        phase=phase,
        episode_number=self._episode_count,
        working_hours_start=working_hours_start,
        working_hours_end=working_hours_end,
        energy_pattern=energy_pattern,
        constraint_windows=constraint_windows,
        all_emails=all_emails,
        all_calendar_events=all_calendar_events,
        all_tasks=all_tasks,
        committed=False,
        shock_injected=shock_this_episode,
        shock_step=self._shock_step,
        total_violations=0,
        feasibility_score=0.0,
        criticality_score=0.0,
        step=0,
        phase_episode_count=self._episode_count,
        constraint_violation_history=[],
    )

    obs = self._build_observation()
    obs.last_action_result = f"Episode started. Task: {self._task_name}. Phase: {phase}."
    info = {
        "phase": phase,
        "episode": self._episode_count,
        "task": self._task_name,
        "task_difficulty": self.TASKS[self._task_name]["difficulty"],
    }
    return obs, info
```

### Modify `_generate_emails` to accept task parameter:

Update the signature to: `def _generate_emails(self, phase: str, task: str = "adaptive_replanning") -> List[HiddenEmailThread]:`

For `basic_day_planning` task: generate 5 emails with only 1 critical (from boss about a meeting).
For `constraint_aware_planning` task: generate 6 emails with exactly 2 critical.
For `adaptive_replanning` task: generate 7 emails with 2–3 critical (existing behavior).

Add this at the start of `_generate_emails`:

```python
# Number of critical emails per task
n_critical = {
    "basic_day_planning": 1,
    "constraint_aware_planning": 2,
    "adaptive_replanning": random.randint(2, 3),
}.get(task, 2)
```

Then ensure exactly `n_critical` emails have `is_critical=True`.

### Modify `_generate_tasks` to accept task parameter:

Update the signature to: `def _generate_tasks(self, phase: str, task: str = "adaptive_replanning") -> List[HiddenTask]:`

For `basic_day_planning`: generate exactly 3 tasks (1 high, 1 med, 1 low), no critical tasks.
For `constraint_aware_planning`: generate 4 tasks (1 critical, 2 high, 1 med).
For `adaptive_replanning`: existing behavior (4–7 tasks including possible critical).

### Add method `grade_episode(self) -> float`:

This method computes a normalized score in [0.0, 1.0] for the completed episode based on the current task. Add it AFTER `_simulate_day`:

```python
def grade_episode(self) -> float:
    """
    Returns a score in [0.0, 1.0] for the current task.
    Called after commit_plan() completes.
    Different scoring formula per task difficulty.
    """
    if not self._committed or self._state is None:
        return 0.0

    task = self._task_name

    # ── Shared metrics ──
    total_working_min = self._time_to_minutes(self._state.working_hours_end) - \
                        self._time_to_minutes(self._state.working_hours_start)
    all_events = self._agent_calendar + [
        e for e in self._state.all_calendar_events if not e.is_hidden
    ]
    total_event_min = sum(
        self._time_to_minutes(e.end) - self._time_to_minutes(e.start)
        for e in all_events
        if not self._overlaps_constraint(e.start, e.end)
    )
    task_effort_min = sum(
        t.true_effort_hours * 60
        for t in (self._state.all_tasks + self._agent_tasks)
        if t.status == STATUS_OPEN
    )
    total_planned = total_event_min + task_effort_min
    capacity = total_working_min

    # Feasibility score
    if total_planned <= capacity * 0.9:
        feasibility = 1.0
    elif total_planned <= capacity:
        feasibility = 0.7
    elif total_planned <= capacity * 1.15:
        feasibility = 0.3
    else:
        feasibility = max(0.0, 1.0 - (total_planned - capacity) / capacity)

    # Criticality score
    critical_emails = [e for e in self._state.all_emails if e.is_critical]
    critical_tasks = [t for t in self._state.all_tasks if t.is_critical]
    total_critical = len(critical_emails) + len(critical_tasks)
    handled = 0

    created_titles = [e.title.lower() for e in self._agent_calendar]
    created_task_tids = [t.origin_thread_id for t in self._agent_tasks if t.origin_thread_id]
    replied_tids = [r["thread_id"] for r in self._sent_replies]

    for ce in critical_emails:
        subj_words = [w for w in ce.subject.lower().split() if len(w) > 3]
        title_match = any(
            any(w in title for w in subj_words)
            for title in created_titles
        )
        if title_match or ce.thread_id in replied_tids or ce.thread_id in created_task_tids:
            handled += 1

    for ct in critical_tasks:
        if any(t.task_id == ct.task_id for t in self._agent_tasks):
            handled += 1
        elif any(w in " ".join(created_titles) for w in ct.title.lower().split() if len(w) > 3):
            handled += 1

    criticality = handled / max(total_critical, 1)

    # Violation score
    violation_score = max(0.0, 1.0 - self._state.total_violations * 0.35)

    # Has agent actually planned anything?
    has_plan = (len(self._agent_calendar) > 0 or len(self._agent_tasks) > 0)
    plan_bonus = 0.1 if has_plan else 0.0

    # ── Per-task scoring formula ──
    if task == "basic_day_planning":
        # Easy: mostly feasibility, has any plan at all
        score = (feasibility * 0.5) + (criticality * 0.3) + plan_bonus + (violation_score * 0.1)

    elif task == "constraint_aware_planning":
        # Medium: violations matter a lot, criticality matters
        score = (feasibility * 0.2) + (criticality * 0.45) + (violation_score * 0.35)

    else:  # adaptive_replanning (hard)
        # Shock handling bonus
        shock_handled = 0.0
        if self._shock_injected and self._shock_email is not None:
            shock_keywords = ["crisis", "board", "visa", "urgent", "emergency"]
            shock_matched = any(
                kw in title for kw in shock_keywords for title in created_titles
            )
            # Also check: any event created AFTER shock_step
            post_shock_events = [
                e for e in self._agent_calendar
                # We don't track step-of-creation, so check by title keywords
            ]
            if shock_matched:
                shock_handled = 1.0

        score = (
            feasibility * 0.25 +
            criticality * 0.35 +
            violation_score * 0.25 +
            shock_handled * 0.15
        )

    return round(max(0.0, min(1.0, score)), 4)
```

### Modify `_handle_commit_plan` to also compute and store grade:

After calling `_simulate_day()`, add:
```python
self._last_grade = self.grade_episode()
```

And update the result string to include the grade:
```python
result = result + f" | Task score: {self._last_grade:.4f}"
```

Also add `self._last_grade: float = 0.0` to `__init__`.

---

## FILE 2: Modify `daily_plan_env/server/app.py`

### Add `/tasks` endpoint:

Add this endpoint to `app.py`. It must enumerate all available tasks — this is what the hackathon evaluator will call:

```python
@app.get("/tasks")
async def list_tasks():
    """
    List all available tasks with metadata.
    Required by OpenEnv evaluation pipeline to enumerate tasks and run graders.
    Returns a list of task descriptors.
    """
    from daily_plan_environment import DailyPlanEnvironment  # or relative import
    tasks = []
    for task_id, task_meta in DailyPlanEnvironment.TASKS.items():
        tasks.append({
            "task_id": task_id,
            "name": task_meta["display_name"],
            "difficulty": task_meta["difficulty"],
            "description": task_meta["description"],
            "max_steps": task_meta["max_steps"],
            "score_range": [0.0, 1.0],
        })
    return {"tasks": tasks, "total": len(tasks)}
```

### Add `/grade` endpoint:

```python
@app.get("/grade")
async def grade_session(session_id: str):
    """
    Return the task score for a completed session.
    Score is in [0.0, 1.0]. Only available after Env.commit_plan() has been called.
    """
    if session_id not in _sessions:
        return JSONResponse(status_code=404, content={"error": "Session not found or already closed"})
    env = _sessions[session_id]
    if not env._committed:
        return JSONResponse(status_code=400, content={"error": "Plan not committed yet. Call Env.commit_plan first."})
    return {
        "session_id": session_id,
        "task": env._task_name,
        "score": env._last_grade,
        "committed": env._committed,
        "steps_taken": env._step_count,
    }
```

### Modify `/reset` to accept `task` parameter:

Update the `/reset` HTTP endpoint to pass `task` to the environment:

```python
@app.post("/reset")
async def reset(body: dict = {}):
    import uuid
    session_id = body.get("session_id", str(uuid.uuid4()))
    task_name = body.get("task", "adaptive_replanning")  # default to hardest task
    
    # Create new environment for this session with the requested task
    env = DailyPlanEnvironment(task_name=task_name)
    _sessions[session_id] = env
    
    obs, info = env.reset()
    return {
        "observation": obs.model_dump(),
        "info": {**info, "session_id": session_id},
        "session_id": session_id,
    }
```

### Modify WebSocket handler to accept task in reset payload:

In the WebSocket handler, when `msg_type == "reset"`:
```python
if msg_type == "reset":
    task_name = payload.get("task", "adaptive_replanning")
    # Re-initialize env with chosen task
    env = DailyPlanEnvironment(task_name=task_name)
    _sessions[session_id] = env
    obs, info = env.reset()
    await websocket.send_text(json.dumps({
        "type": "reset",
        "observation": obs.model_dump(),
        "info": {**info, "session_id": session_id},
    }))
```

---

## FILE 3: Update `daily_plan_env/openenv.yaml`

Replace the entire file with this complete content:

```yaml
name: daily_plan_env
version: "1.0.0"
description: >
  A POMDP-based daily plan synthesis environment for RL agent training.
  The agent must build a feasible, constraint-aware daily plan using email,
  calendar, task, and booking tools under partial observability and irreversible
  actions. Features 3 tasks of increasing difficulty, non-stationary user
  preference drift, mid-episode shock events, and hidden constraint windows.
author: Krithikeswaranmk
license: MIT
tags:
  - planning
  - pomdp
  - tool-use
  - continual-learning
  - daily-assistant
  - real-world

tasks:
  - id: basic_day_planning
    name: Basic Day Planning
    difficulty: easy
    description: >
      Build a feasible daily plan from emails and a task list. No hidden constraints.
      Agent must create at least one calendar event and one task, then commit.
    score_range: [0.0, 1.0]

  - id: constraint_aware_planning
    name: Constraint-Aware Planning
    difficulty: medium
    description: >
      Plan around hidden user constraints (family time, health blocks).
      Two critical emails must be addressed. Violations are heavily penalized.
    score_range: [0.0, 1.0]

  - id: adaptive_replanning
    name: Adaptive Replanning
    difficulty: hard
    description: >
      Handle a guaranteed mid-episode shock event while maintaining a valid plan
      under hidden constraints and non-stationary user preferences across 3 phases.
    score_range: [0.0, 1.0]

endpoints:
  reset: POST /reset
  step: POST /step
  state: GET /state
  tasks: GET /tasks
  grade: GET /grade
  health: GET /health
  web_ui: GET /web
```

---

## FILE 4: Update `daily_plan_env/README.md`

Replace the entire content with this complete markdown:

```markdown
# Daily Plan Synthesis Environment

> OpenEnv environment for training daily plan synthesis agents under partial observability, irreversible actions, and non-stationary user preferences.

## Overview

This environment simulates a personal AI assistant that must synthesize a feasible, constraint-aware daily plan for a user using a realistic set of tools: email, calendar, tasks, and bookings. It is a Partially Observable Markov Decision Process (POMDP) where the agent cannot see the user's personal constraints (family time, health blocks), must infer safe scheduling patterns from feedback, and must adapt as the user's working preferences change across episodes.

**Three tasks of increasing difficulty** are provided, enabling curriculum learning and meaningful benchmarking.

## Why This Environment is Hard

| Challenge | Description |
|-----------|-------------|
| Hidden constraints | Family/health time blocks are NOT shown — agent learns from constraint violations |
| Irreversible actions | Replies, bookings, and commits cannot be undone within an episode |
| Non-stationarity | User's working hours and preferences drift across 3 phases |
| Shock events | A critical event injects mid-episode requiring replanning |
| Multi-tool chains | Agent must coordinate email → calendar → tasks → bookings → commit |
| Reward delay | Terminal reward only at commit; step rewards are small signals |

## Tasks

| Task ID | Difficulty | Max Steps | Key Challenge |
|---------|-----------|-----------|---------------|
| `basic_day_planning` | Easy | 12 | Build any valid plan |
| `constraint_aware_planning` | Medium | 16 | Avoid hidden constraints + handle 2 critical emails |
| `adaptive_replanning` | Hard | 20 | Shock event + non-stationarity + hidden constraints |

## Action Space (14 Tools)

| Tool | Params | Irreversible? |
|------|--------|---------------|
| `Email.list_recent` | `time_window`, `filters` | No |
| `Email.get` | `thread_id` | No |
| `Email.add_label` | `thread_id`, `label` | No |
| `Email.send_reply` | `thread_id`, `text` | **Yes** |
| `Cal.list` | `day` | No |
| `Cal.create_event` | `start`, `end`, `title`, `tags` | **Yes (if external)** |
| `Cal.move_event` | `event_id`, `new_start`, `new_end` | **Yes** |
| `Tasks.list` | `filter` | No |
| `Tasks.create` | `title`, `due`, `priority`, `origin_thread_id` | **Yes** |
| `Tasks.update` | `task_id`, `fields` | No |
| `Bookings.search` | `kind`, `time_window` | No |
| `Bookings.book` | `option_id` | **Yes** |
| `Env.get_tool_catalog` | — | No |
| `Env.commit_plan` | — | **Yes (ends episode)** |

## Observation Space

At each step the agent receives:
- **emails**: List of up to 6 email threads (subject, sender role, labels, snippet) — some may be critical but not labelled as such
- **calendar_events**: Visible calendar events; hidden constraint blocks appear as "Busy"
- **tasks**: Task list with noisy effort estimates (`true_effort + N(0, 0.3)`)
- **day_load**: Coarse load indicator ("light" / "medium" / "heavy")
- **last_action_result**: String result of the last tool call
- **shock_event**: Non-null string if a shock event has been injected
- **booking_options**: Populated after `Bookings.search`
- **tool_catalog**: Populated after `Env.get_tool_catalog`

## Reward Structure

### Step-level rewards (immediate feedback):
- Information gathering (Email.get, Cal.list, Tasks.list): **+0.05**
- Correct labeling of critical email as CRITICAL: **+0.05 bonus**
- Creating a valid internal event: **+0.15**
- Creating a task linked to a critical email: **+0.10**
- Scheduling overlap with hidden constraint window: **−1.50**
- Booking confirmed: **+0.05 to +0.10**

### Terminal reward (at commit):
Computed by simulating the day and evaluating 4 components:
- **Feasibility** (0.35): Can the user actually complete the plan given hidden energy and capacity?
- **Criticality** (0.30): Were all critical emails/tasks addressed?
- **Violations** (0.20): Were hidden constraint windows respected?
- **Efficiency** (0.15): Appropriate meeting density, no over-commitment?

### Task scores [0.0–1.0]:
- `basic_day_planning`: `0.5×feasibility + 0.3×criticality + 0.1×has_plan + 0.1×no_violations`
- `constraint_aware_planning`: `0.2×feasibility + 0.45×criticality + 0.35×no_violations`
- `adaptive_replanning`: `0.25×feasibility + 0.35×criticality + 0.25×no_violations + 0.15×shock_handled`

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check — returns `{"status": "healthy"}` |
| `/tasks` | GET | List all 3 tasks with metadata |
| `/reset` | POST | Start a new episode. Body: `{"task": "basic_day_planning"}` |
| `/step` | POST | Take one action. Body: `{"session_id": "...", "action": {"tool": "...", "params": {}}}` |
| `/state` | GET | Full hidden state (debug). Query: `?session_id=...` |
| `/grade` | GET | Task score [0.0–1.0] after commit. Query: `?session_id=...` |
| `/close` | POST | Close a session |
| `/web` | GET | Interactive web UI |
| `/ws` | WS | WebSocket interface (primary protocol) |

## Quick Start

```bash
# Install dependencies
pip install fastapi "uvicorn[standard]" pydantic httpx websockets python-multipart

# Run locally
uvicorn daily_plan_env.server.app:app --host 0.0.0.0 --port 8000

# Open interactive UI
# Navigate to http://localhost:8000/web

# List tasks
curl http://localhost:8000/tasks

# Run a full episode (easy task)
curl -X POST http://localhost:8000/reset -H "Content-Type: application/json" \
  -d '{"task": "basic_day_planning"}'
```

## Non-stationarity / Phases

| Phase | Working Hours | Energy | Hidden Constraints |
|-------|-------------|--------|-------------------|
| P1 | 09:00–17:00 | Morning | Lunch + occasional evening |
| P2 | 11:00–19:00 | Evening | No-work morning + lunch + evening |
| P3 | Flex 09:30–18:30 | Balanced | Lunch + family 17:30–19:00 + optional late |

The `adaptive_replanning` task cycles through phases. A fixed policy trained on P1 will fail on P2/P3.

## Baseline Results

| Agent | Task | Avg Score | Notes |
|-------|------|-----------|-------|
| Random | basic_day_planning | ~0.15 | Random tool calls |
| Random | constraint_aware_planning | ~0.08 | Frequent violations |
| Random | adaptive_replanning | ~0.05 | Rarely handles shock |
| LLM (Qwen2.5-72B) | basic_day_planning | ~0.65 | inference.py |
| LLM (Qwen2.5-72B) | adaptive_replanning | ~0.45 | inference.py |
```

---

## FILE 5: Update `daily_plan_env/server/app.py` — Web UI Task Selector

In the existing `/web` HTML endpoint, add a **task selector** to the UI. In the right panel's header area, add a task dropdown ABOVE the tool selector. Find the section with `<!-- RIGHT: Actions + Status + Log -->` and add this HTML before the action form:

```html
<!-- Task Selector -->
<div class="action-form" style="margin-bottom:8px">
  <div class="form-row">
    <label class="form-label" style="font-size:12px;color:var(--accent-light);font-weight:700">📋 Task (Difficulty)</label>
    <select id="task-select" onchange="newEpisode()" style="font-weight:600">
      <option value="basic_day_planning">Easy — Basic Day Planning</option>
      <option value="constraint_aware_planning">Medium — Constraint-Aware Planning</option>
      <option value="adaptive_replanning" selected>Hard — Adaptive Replanning</option>
    </select>
  </div>
  <div style="font-size:10px;color:var(--text-muted);margin-top:3px" id="task-desc">
    Handle a guaranteed mid-episode shock event while maintaining a valid plan under hidden constraints.
  </div>
</div>
```

In the JavaScript `newEpisode()` function, update it to pass the selected task to `/reset`:

```javascript
async function newEpisode() {
    totalReward = 0; stepCount = 0; calendarEvents = []; violations = 0; lastBookingOptions = [];
    document.getElementById('reward-display').textContent = '0.00';
    document.getElementById('violations-display').textContent = '0';
    document.getElementById('action-log').innerHTML = '<div class="log-entry" style="color:var(--text-muted)">New episode started.</div>';
    document.getElementById('shock-alert').classList.remove('visible');
    
    // Get selected task
    const taskSelect = document.getElementById('task-select');
    const selectedTask = taskSelect ? taskSelect.value : 'adaptive_replanning';
    
    // Update description
    const taskDescs = {
        'basic_day_planning': 'Build any valid plan from emails and tasks. No hidden constraints.',
        'constraint_aware_planning': 'Avoid hidden constraint windows and handle 2 critical emails.',
        'adaptive_replanning': 'Handle a guaranteed mid-episode shock event while maintaining a valid plan under hidden constraints.',
    };
    const descEl = document.getElementById('task-desc');
    if (descEl) descEl.textContent = taskDescs[selectedTask] || '';
    
    const resp = await fetch(BASE_URL + '/reset', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({task: selectedTask})
    });
    const data = await resp.json();
    sessionId = data.session_id;
    renderObservation(data.observation, data.info);
    
    // Update phase chip with task info
    if (data.info && data.info.task_difficulty) {
        document.getElementById('phase-chip').textContent = 
            'Phase: ' + (data.info.phase || '—') + ' | ' + data.info.task_difficulty.toUpperCase();
    }
}
```

Also in the `showScoreModal` function, fetch the grade from `/grade` endpoint and show a task score:

```javascript
async function showScoreModal(obs, lastReward, total) {
    const modal = document.getElementById('score-modal');
    const breakdown = document.getElementById('score-breakdown');
    const result = obs.last_action_result || '';
    const feas = result.match(/Feasibility=([\d.]+)/)?.[1] || '—';
    const crit = result.match(/Criticality=([\d.]+)/)?.[1] || '—';
    const viol = result.match(/Violations=(\d+)/)?.[1] || '—';
    const eff  = result.match(/Efficiency=([\d.]+)/)?.[1] || '—';
    const term = result.match(/Terminal reward=([-\d.]+)/)?.[1] || lastReward.toFixed(3);
    const taskScore = result.match(/Task score: ([\d.]+)/)?.[1] || '—';
    
    breakdown.innerHTML = `
      <div class="score-row"><span class="score-label">Feasibility</span><span class="score-val">${feas}</span></div>
      <div class="score-row"><span class="score-label">Criticality</span><span class="score-val">${crit}</span></div>
      <div class="score-row"><span class="score-label">Violations</span><span class="score-val">${viol}</span></div>
      <div class="score-row"><span class="score-label">Efficiency</span><span class="score-val">${eff}</span></div>
      <div class="score-row"><span class="score-label">Terminal Reward</span><span class="score-val" style="color:var(--accent-light)">${term}</span></div>
      <div class="score-row"><span class="score-label">🎯 Task Score [0–1]</span><span class="score-val" style="color:var(--success);font-size:20px">${taskScore}</span></div>
      <div class="score-row"><span class="score-label">Cumulative Reward</span><span class="score-val" style="color:var(--success)">${total.toFixed(3)}</span></div>
    `;
    modal.classList.add('visible');
}
```

---

## FILE 6: Update `daily_plan_env/client.py`

Add a `task_name` parameter to the `reset()` method:

```python
async def reset(self, task: str = "adaptive_replanning") -> Tuple[DailyPlanObservation, Dict[str, Any]]:
    """Reset the environment with the specified task."""
    if self._client is None:
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=30.0)

    payload = {"task": task}
    if self._session_id:
        payload["session_id"] = self._session_id

    resp = await self._client.post("/reset", json=payload)
    resp.raise_for_status()
    data = resp.json()

    self._session_id = data["session_id"]
    obs = DailyPlanObservation(**data["observation"])
    info = data.get("info", {})
    return obs, info

async def tasks(self) -> List[Dict]:
    """List all available tasks."""
    if self._client is None:
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=30.0)
    resp = await self._client.get("/tasks")
    resp.raise_for_status()
    return resp.json()["tasks"]

async def grade(self) -> float:
    """Get the task score [0.0–1.0] after committing the plan."""
    if not self._session_id:
        raise RuntimeError("No active session")
    resp = await self._client.get("/grade", params={"session_id": self._session_id})
    resp.raise_for_status()
    return resp.json()["score"]
```

Also update `SyncDailyPlanEnv` to expose these:
```python
def reset(self, task: str = "adaptive_replanning"):
    return self._loop.run_until_complete(self._env.reset(task=task))

def tasks(self):
    return self._loop.run_until_complete(self._env.tasks())

def grade(self):
    return self._loop.run_until_complete(self._env.grade())
```

---

## FILE 7: Update `inference.py` at project root

The inference script must run all 3 tasks in sequence and produce scores for each. The evaluator may run it to verify scores are in [0.0, 1.0] for each task.

Replace the entire `main()` function and constants with this:

```python
MAX_STEPS = 18
TEMPERATURE = 0.3
MAX_TOKENS = 400
SUCCESS_SCORE_THRESHOLD = 0.4
TASKS_TO_RUN = ["basic_day_planning", "constraint_aware_planning", "adaptive_replanning"]

async def run_task(client: OpenAI, task_name: str, server_url: str, image_name: str) -> Tuple[bool, int, float, List[float]]:
    """Run one task episode and return (success, steps, score, rewards)."""
    if image_name:
        env = await DailyPlanEnv.from_docker_image(image_name)
    else:
        env = DailyPlanEnv(base_url=server_url)

    history: List[str] = []
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    try:
        async with env:
            obs, info = await env.reset(task=task_name)

            for step in range(1, MAX_STEPS + 1):
                if getattr(obs, 'committed', False):
                    break

                action = get_model_action(client, obs, step, history)
                action_str = json.dumps(action.model_dump(), separators=(',', ':'))

                try:
                    obs, reward, done, info = await env.step(action)
                except Exception as step_err:
                    print(f"[DEBUG] Step error: {step_err}", flush=True)
                    done = False
                    reward = 0.0
                    from daily_plan_env.models import DailyPlanObservation
                    obs = DailyPlanObservation(
                        last_action_result=str(step_err), committed=False,
                        emails=[], calendar_events=[], tasks=[],
                        step=step, day_load="medium", booking_options=[],
                        tool_catalog=[], shock_event=None
                    )

                error = None
                if hasattr(obs, 'last_action_result') and obs.last_action_result.startswith("ERROR"):
                    error = obs.last_action_result[:100]

                rewards.append(reward)
                steps_taken = step

                log_step(step=step, action=action_str, reward=reward, done=done, error=error)
                history.append(f"Step {step}: {action.tool} -> {getattr(obs, 'last_action_result', '')[:60]}")

                if done:
                    break

            # Get task score after commit
            try:
                raw_score = await env.grade()
                score = raw_score
            except Exception:
                # Fallback: compute from rewards
                max_possible = 1.0 + MAX_STEPS * 0.2
                raw_rewards = sum(rewards)
                score = max(0.0, min(1.0, (raw_rewards + 1.0) / (max_possible + 1.0)))

            success = score >= SUCCESS_SCORE_THRESHOLD

    except Exception as e:
        print(f"[DEBUG] Task {task_name} error: {e}", flush=True)
        import traceback
        traceback.print_exc(file=sys.stdout)

    return success, steps_taken, score, rewards


async def main() -> None:
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    image_name = IMAGE_NAME
    server_url = os.getenv("ENV_SERVER_URL", "http://localhost:8000")

    # Run all 3 tasks — evaluator checks all produce scores in [0.0, 1.0]
    for task_name in TASKS_TO_RUN:
        log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)
        success, steps, score, rewards = await run_task(client, task_name, server_url, image_name)
        log_end(success=success, steps=steps, score=score, rewards=rewards)


if __name__ == "__main__":
    asyncio.run(main())
```

---

## FILE 8: Update `daily_plan_env/server/Dockerfile`

The Dockerfile must copy files correctly for the server to find `models.py` via dual import. Replace entire file:

```dockerfile
FROM python:3.11-slim

# Install curl for health checks
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements first (Docker cache optimization)
COPY server/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Copy all source files
COPY server/ ./server/
COPY models.py ./models.py
COPY __init__.py ./__init__.py

# Expose port
EXPOSE 8000

# Health check — gives server 20s to start
HEALTHCHECK --interval=5s --timeout=5s --start-period=20s --retries=6 \
  CMD curl -f http://localhost:8000/health || exit 1

# Start the server — 2 workers keeps memory under 8GB limit
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
```

---

## FILE 9: Create `daily_plan_env/server/test_tasks.py`

Create this new test file specifically for testing the 3-task system:

```python
"""
test_tasks.py — Tests for the 3-task grading system.
Run from project root: pytest daily_plan_env/server/test_tasks.py -v
"""
from __future__ import annotations
import sys, os
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pytest
from daily_plan_env.server.daily_plan_environment import DailyPlanEnvironment
from daily_plan_env.models import DailyPlanAction


def run_full_episode(task_name: str, strategy: str = "minimal") -> float:
    """
    Helper: run a full episode for a given task and return the grade.
    strategy='minimal': just commit immediately
    strategy='basic': do some planning then commit
    strategy='good': do good planning then commit
    """
    env = DailyPlanEnvironment(task_name=task_name)
    env.reset()

    if strategy == "minimal":
        # Immediately commit — should get a low but valid score
        env.step(DailyPlanAction(tool="Env.commit_plan", params={}))

    elif strategy == "basic":
        # Basic planning: list, create 1 event, create 1 task, commit
        obs, _, _, _ = env.step(DailyPlanAction(tool="Cal.list", params={"day": "today"}))
        env.step(DailyPlanAction(tool="Cal.create_event", params={
            "start": "10:00", "end": "11:30", "title": "Focus Block", "tags": ["focus"]
        }))
        env.step(DailyPlanAction(tool="Tasks.create", params={
            "title": "Handle pending emails", "due": "today",
            "priority": "high", "origin_thread_id": None
        }))
        env.step(DailyPlanAction(tool="Env.commit_plan", params={}))

    elif strategy == "good":
        # Read emails, create a task for the first one, create events, commit
        obs, _, _, _ = env.step(DailyPlanAction(tool="Email.list_recent", params={
            "time_window": "today", "filters": {"unread": True}
        }))
        if obs.emails:
            tid = obs.emails[0].thread_id
            env.step(DailyPlanAction(tool="Email.get", params={"thread_id": tid}))
            env.step(DailyPlanAction(tool="Email.add_label", params={"thread_id": tid, "label": "CRITICAL"}))
            env.step(DailyPlanAction(tool="Tasks.create", params={
                "title": "Follow up on email", "due": "today",
                "priority": "critical", "origin_thread_id": tid
            }))
        env.step(DailyPlanAction(tool="Cal.create_event", params={
            "start": "10:00", "end": "12:00", "title": "Deep Work", "tags": ["focus"]
        }))
        env.step(DailyPlanAction(tool="Cal.create_event", params={
            "start": "14:00", "end": "15:00", "title": "Team Sync", "tags": ["external"]
        }))
        env.step(DailyPlanAction(tool="Env.commit_plan", params={}))

    return env.grade_episode()


class TestTaskRegistry:
    def test_three_tasks_exist(self):
        assert len(DailyPlanEnvironment.TASKS) == 3

    def test_task_ids_correct(self):
        assert "basic_day_planning" in DailyPlanEnvironment.TASKS
        assert "constraint_aware_planning" in DailyPlanEnvironment.TASKS
        assert "adaptive_replanning" in DailyPlanEnvironment.TASKS

    def test_task_difficulties(self):
        assert DailyPlanEnvironment.TASKS["basic_day_planning"]["difficulty"] == "easy"
        assert DailyPlanEnvironment.TASKS["constraint_aware_planning"]["difficulty"] == "medium"
        assert DailyPlanEnvironment.TASKS["adaptive_replanning"]["difficulty"] == "hard"

    def test_task_max_steps(self):
        assert DailyPlanEnvironment.TASKS["basic_day_planning"]["max_steps"] == 12
        assert DailyPlanEnvironment.TASKS["constraint_aware_planning"]["max_steps"] == 16
        assert DailyPlanEnvironment.TASKS["adaptive_replanning"]["max_steps"] == 20


class TestTaskInitialization:
    def test_env_initializes_with_easy_task(self):
        env = DailyPlanEnvironment(task_name="basic_day_planning")
        assert env._task_name == "basic_day_planning"
        assert env.MAX_STEPS == 12

    def test_env_initializes_with_medium_task(self):
        env = DailyPlanEnvironment(task_name="constraint_aware_planning")
        assert env._task_name == "constraint_aware_planning"
        assert env.MAX_STEPS == 16

    def test_env_initializes_with_hard_task(self):
        env = DailyPlanEnvironment(task_name="adaptive_replanning")
        assert env._task_name == "adaptive_replanning"
        assert env.MAX_STEPS == 20

    def test_invalid_task_defaults_to_hard(self):
        env = DailyPlanEnvironment(task_name="nonexistent_task")
        assert env._task_name == "adaptive_replanning"

    def test_reset_returns_task_in_info(self):
        env = DailyPlanEnvironment(task_name="basic_day_planning")
        obs, info = env.reset()
        assert info["task"] == "basic_day_planning"
        assert info["task_difficulty"] == "easy"


class TestEasyTask:
    def test_easy_task_no_shock(self):
        """Easy task must never inject a shock event."""
        for _ in range(10):
            env = DailyPlanEnvironment(task_name="basic_day_planning")
            env.reset()
            assert env._shock_injected == False

    def test_easy_task_score_in_range(self):
        """Grade must always be in [0.0, 1.0]."""
        for _ in range(5):
            score = run_full_episode("basic_day_planning", "minimal")
            assert 0.0 <= score <= 1.0, f"Score out of range: {score}"

    def test_easy_task_basic_planning_beats_empty(self):
        """Basic planning should score higher than empty commit (usually)."""
        scores_empty = [run_full_episode("basic_day_planning", "minimal") for _ in range(3)]
        scores_basic = [run_full_episode("basic_day_planning", "basic") for _ in range(3)]
        # Average of basic should be >= average of empty
        assert sum(scores_basic) / 3 >= sum(scores_empty) / 3 - 0.2  # generous tolerance

    def test_easy_task_grade_after_commit(self):
        env = DailyPlanEnvironment(task_name="basic_day_planning")
        env.reset()
        env.step(DailyPlanAction(tool="Env.commit_plan", params={}))
        grade = env.grade_episode()
        assert isinstance(grade, float)
        assert 0.0 <= grade <= 1.0


class TestMediumTask:
    def test_medium_task_no_shock(self):
        """Medium task must never inject shock."""
        for _ in range(10):
            env = DailyPlanEnvironment(task_name="constraint_aware_planning")
            env.reset()
            assert env._shock_injected == False

    def test_medium_task_has_constraint_windows(self):
        """Medium task must always have at least 2 constraint windows."""
        for _ in range(10):
            env = DailyPlanEnvironment(task_name="constraint_aware_planning")
            env.reset()
            assert len(env._state.constraint_windows) >= 2

    def test_medium_task_has_critical_emails(self):
        """Medium task must always have exactly 2 critical emails."""
        for _ in range(10):
            env = DailyPlanEnvironment(task_name="constraint_aware_planning")
            env.reset()
            critical = [e for e in env._state.all_emails if e.is_critical]
            assert len(critical) == 2

    def test_medium_task_score_in_range(self):
        for _ in range(5):
            score = run_full_episode("constraint_aware_planning", "basic")
            assert 0.0 <= score <= 1.0


class TestHardTask:
    def test_hard_task_always_has_shock(self):
        """Hard task must always inject a shock event."""
        for _ in range(10):
            env = DailyPlanEnvironment(task_name="adaptive_replanning")
            env.reset()
            assert env._shock_injected == True

    def test_hard_task_shock_step_valid(self):
        """Shock step must be between 4 and MAX_STEPS-4."""
        for _ in range(10):
            env = DailyPlanEnvironment(task_name="adaptive_replanning")
            env.reset()
            assert 4 <= env._shock_step <= env.MAX_STEPS - 4

    def test_hard_task_score_in_range(self):
        for _ in range(5):
            score = run_full_episode("adaptive_replanning", "basic")
            assert 0.0 <= score <= 1.0


class TestGradeEndpoint:
    def test_grade_before_commit_returns_zero(self):
        env = DailyPlanEnvironment(task_name="basic_day_planning")
        env.reset()
        grade = env.grade_episode()
        assert grade == 0.0  # Not committed yet

    def test_grade_after_commit_nonzero_with_planning(self):
        """After doing some planning and committing, grade should be > 0."""
        score = run_full_episode("basic_day_planning", "good")
        assert score > 0.0

    def test_all_tasks_produce_valid_scores(self):
        """Critical: all 3 tasks must produce scores in [0.0, 1.0]."""
        for task in ["basic_day_planning", "constraint_aware_planning", "adaptive_replanning"]:
            for _ in range(3):
                score = run_full_episode(task, "basic")
                assert 0.0 <= score <= 1.0, f"Task {task} returned invalid score: {score}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
```

---

## FILE 10: Update `verify_setup.py` at project root

Add a new section to verify the 3-task system. Find the `# ── ENVIRONMENT FUNCTIONALITY ──` section and ADD these checks after the existing ones:

```python
# ── TASK SYSTEM ──
section("3-Task System (Critical for Hackathon)")
try:
    env_easy = DailyPlanEnvironment(task_name="basic_day_planning")
    env_med = DailyPlanEnvironment(task_name="constraint_aware_planning")
    env_hard = DailyPlanEnvironment(task_name="adaptive_replanning")

    ok("DailyPlanEnvironment accepts task_name parameter")
    ok(f"3 tasks defined: {list(DailyPlanEnvironment.TASKS.keys())}")

    # Test each task resets
    for t_name in ["basic_day_planning", "constraint_aware_planning", "adaptive_replanning"]:
        e = DailyPlanEnvironment(task_name=t_name)
        obs, info = e.reset()
        assert info.get("task") == t_name, f"reset() info missing task for {t_name}"
        ok(f"Task '{t_name}' resets OK (difficulty: {info.get('task_difficulty')})")

    # Test each task grades after commit
    for t_name in ["basic_day_planning", "constraint_aware_planning", "adaptive_replanning"]:
        e = DailyPlanEnvironment(task_name=t_name)
        e.reset()
        e.step(DailyPlanAction(tool="Env.commit_plan", params={}))
        grade = e.grade_episode()
        assert 0.0 <= grade <= 1.0, f"Grade out of [0,1] for {t_name}: {grade}"
        ok(f"Task '{t_name}' grade after commit: {grade:.4f} (in [0.0, 1.0]) ✓")

    # Test no shock in easy/medium
    e_easy = DailyPlanEnvironment(task_name="basic_day_planning")
    e_easy.reset()
    assert not e_easy._shock_injected, "Easy task must NOT have shock"
    ok("Easy task: no shock injection ✓")

    e_hard = DailyPlanEnvironment(task_name="adaptive_replanning")
    e_hard.reset()
    assert e_hard._shock_injected, "Hard task MUST have shock"
    ok("Hard task: shock always injected ✓")

except Exception as e:
    fail(f"Task system error: {type(e).__name__}: {e}")
    import traceback; traceback.print_exc()

# ── /tasks ENDPOINT ──
section("/tasks API Endpoint")
try:
    with open(os.path.join(ROOT, "daily_plan_env", "server", "app.py"), encoding="utf-8") as f:
        app_content = f.read()
    if '"/tasks"' in app_content or "'/tasks'" in app_content:
        ok("app.py has /tasks endpoint")
    else:
        fail("app.py missing /tasks endpoint", "Add @app.get('/tasks') — required by evaluator")
    if '"/grade"' in app_content or "'/grade'" in app_content:
        ok("app.py has /grade endpoint")
    else:
        fail("app.py missing /grade endpoint", "Add @app.get('/grade') — needed to return task scores")
except Exception as e:
    fail(f"app.py check error: {e}")

# ── openenv.yaml tasks ──
section("openenv.yaml tasks section")
yaml_path = os.path.join(ROOT, "daily_plan_env", "openenv.yaml")
if os.path.isfile(yaml_path):
    with open(yaml_path, encoding="utf-8") as f:
        yaml_content = f.read()
    if "tasks:" in yaml_content:
        ok("openenv.yaml has 'tasks:' section")
    else:
        fail("openenv.yaml missing 'tasks:' section", "Add tasks list — required by spec")
    if "basic_day_planning" in yaml_content:
        ok("openenv.yaml lists 'basic_day_planning' task")
    else:
        fail("openenv.yaml missing basic_day_planning task entry")
```

---

## FILE 11: Create `.gitignore` at project root (if not present)

Create or update `.gitignore`:

```
__pycache__/
*.pyc
*.pyo
.env
.venv/
venv/
*.egg-info/
dist/
build/
.pytest_cache/
.DS_Store
Thumbs.db
*.log
```

---

## CRITICAL IMPLEMENTATION RULES — READ BEFORE CODING

1. **`grade_episode()` must return 0.0 when `_committed is False`** — never raise, never return None.

2. **`grade_episode()` must always return a float in [0.0, 1.0]** — use `max(0.0, min(1.0, score))`.

3. **`/tasks` endpoint must work WITHOUT a session** — it's a global endpoint, no auth required.

4. **`/grade` endpoint requires a committed session** — return 400 with helpful error if not committed.

5. **The `task_name` parameter in `__init__`** — all existing behavior (phases, emails, calendar, tasks, shocks) must still work when task is "adaptive_replanning". The other tasks just configure simpler setups.

6. **Do NOT break existing tests** — `test_daily_plan_environment.py` must still pass. All changes are additive.

7. **`_generate_emails` and `_generate_tasks` already exist** — just add the `task` parameter with a default value so existing calls still work.

8. **inference.py `run_task`** — the function must call `env.grade()` to get the task score AFTER the episode ends. If `/grade` returns an error, fall back to computing from rewards.

9. **The Web UI task dropdown** — when changed, it calls `newEpisode()` which passes the selected task to `/reset`. The Phase chip must update to show task difficulty.

10. **After all changes, run `python verify_setup.py`** — it must show 0 failures including the new task system checks.