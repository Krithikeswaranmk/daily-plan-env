# Daily Plan Environment

A lightweight Python package to model, validate, and run a "daily plan" environment for task scheduling and evaluation. This repository contains the daily-plan environment, API server, and tests suitable for interview or take-home assessment review.

## Why this project
- Clear problem: simulate a user's daily tasks and provide evaluation hooks for automation, testing, and integration.
- Recruiter-friendly: includes setup, tests, design notes, and acceptance criteria so reviewers can quickly validate correctness.

## Features
- Task modeling and validation utilities
- Small API server for interacting with the environment
- Unit tests demonstrating correctness and edge cases
- Dockerfile and local dev instructions

## Quick Start (developer)
Prerequisites: Python 3.9+, Git, optional Docker

1. Clone the repo (or open this project):

```bash
git clone https://github.com/Krithikeswaranmk/daily-plan-env.git
cd daily-plan-env
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv
# Windows
.\.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run tests:

```bash
pytest -q
```

## Running the app (local)
Start the server for manual testing:

```bash
python server/app.py
# or use the provided tasks or Dockerfile for containerized runs
```

Then visit the server endpoints (see server/app.py) to interact with the environment.

## Project layout
- `daily_plan_env/` — core package and utilities
- `server/` — small API wrapper and examples
- `tests/` or `*_test.py` — unit tests demonstrating expected behavior
- `Dockerfile` — container instructions

## Acceptance Criteria (for recruiters)
This project is intentionally structured to make it easy to verify the typical recruitment checklist:

- Functionality: Unit tests cover core behavior and edge cases (run `pytest`).
- Readability: Code is modular with clear responsibilities and docstrings.
- Reproducibility: `requirements.txt` + `Dockerfile` allow reproducible runs.
- API: Minimal server provides endpoints for automated integration tests.
- Extensibility: Small codebase that can be extended with more scenarios or metrics.

Checklist for reviewers:
- [ ] `pytest` passes
- [ ] `server/app.py` starts without errors
- [ ] Core functions include docstrings and type hints

## How to evaluate quickly
1. Run `pytest -q` — tests should pass.
2. Start the server and call the endpoints used in tests.
3. Inspect `daily_plan_env/models.py` and `daily_plan_env/client.py` to validate design decisions.

## Contributing
Fork, branch, add tests for your change, and open a PR. Keep commits small and focused.

## License
Specify an appropriate license in `LICENSE` (e.g., MIT) if you intend to open-source this.

## Contact
Project maintainer: see repository owner GitHub profile.

---
This README is designed to help recruiters and reviewers validate the project quickly. If you want, I can also:

- Add CI (GitHub Actions) to run `pytest` on each PR
- Add badges for build/test status and coverage
- Push the README and open a PR or push directly to your remote (requires credentials)
# Daily Plan Synthesis Environment - OpenEnv

> A POMDP-based RL environment for training daily plan synthesis agents under partial observability, irreversible actions, and non-stationary user preference drift.

## Overview

Daily Plan Synthesis is a realistic, tool-using environment where one episode represents one workday. The agent receives noisy and incomplete signals from inbox, calendar, tasks, and booking systems, then must synthesize a feasible daily plan before committing. This reflects a common real-world assistant workflow: gather information, prioritize critical items, allocate time, and finalize a schedule under uncertainty.

The environment is intentionally partially observable. Some constraints are hidden and only surfaced indirectly through penalties or downstream outcomes. Actions can also be irreversible: replies can lock commitments, bookings persist, and commit ends the episode. As a result, the policy must balance exploration and exploitation, not just maximize immediate dense reward.

This makes the benchmark well suited for studying sequential tool use, delayed credit assignment, and continual adaptation. Across episodes, the user preference profile drifts through multiple phases, so robust policies must infer phase shifts and adapt planning behavior online.

## Why This Environment Is Unique

| Feature | Other Envs | This Env |
|------|--------|-------|
| Partial observability (hidden constraint windows) | Often limited or synthetic | Core mechanic; hidden windows affect rewards and feasibility |
| Irreversible actions (replies, bookings, commits) | Rarely explicit | Explicit and frequent with delayed consequences |
| Non-stationary reward landscape (3 user phases) | Commonly stationary | Built-in phase drift with occasional surprise phase |
| Multi-tool orchestration (5 tool families, 14 operations) | Usually 1-2 APIs | Email + Calendar + Tasks + Bookings + Env controls |
| Sparse-to-dense reward (step rewards + terminal simulation) | Often dense only | Hybrid per-step shaping plus terminal simulation score |
| Shock event handling (mid-episode injection) | Infrequent | Randomly injected urgent event requiring replanning |
| Human-playable web UI (yes/no) | Often no | Yes, served at /web |
| Real-world task analog (daily planning) | Sometimes abstract | Direct analog to personal/work assistant planning |

## Environment Details

### State Space

Hidden user state includes working-hour boundaries, energy pattern, hidden constraint windows, and phase-driven preferences that shift over episodes. It also contains true criticality of items, true task effort, and simulator bookkeeping (violations, phase history, scores).

Observable state includes email threads, calendar events (with hidden blocks represented as Busy), tasks with noisy estimated effort, booking options from recent searches, current step, day-load estimate, last action result, and shock-event surface text when injected.

### Action Space

| Tool | Params | Irreversible? | Notes |
|------|--------|---------------|-------|
| Email.list_recent | time_window, filters(unread, from_role) | No | Returns matching recent threads summary |
| Email.get | thread_id | No | Retrieves thread details and boosts critical triage reward |
| Email.add_label | thread_id, label | No | Labels thread; better reward when critical labeled correctly |
| Email.send_reply | thread_id, text | Yes | Reply may create locked external event if time parsed |
| Cal.list | day | No | Lists calendar including Busy hidden blocks |
| Cal.create_event | start, end, title, tags | Yes (practically) | Created event persists; overlap penalties apply |
| Cal.move_event | event_id, new_start, new_end | No | Fails for non-movable events; may still incur overlap penalty |
| Tasks.list | filter | No | Filter can be all/open/critical |
| Tasks.create | title, due, priority, origin_thread_id | Yes | Created task persists and affects planning load |
| Tasks.update | task_id, fields(status/due/priority) | No | Only agent-created tasks are mutable |
| Bookings.search | kind, time_window | No | Returns candidate booking options |
| Bookings.book | option_id | Yes | Confirms one option and may trigger constraint penalty |
| Env.commit_plan | none | Yes | Ends episode and runs full day simulation |
| Env.get_tool_catalog | none | No | Returns phase-aware preferred/legacy tool metadata |

### Reward Structure

Step rewards provide dense guidance for information gathering, critical handling, and safe scheduling. Positive signals include useful listing/get actions, correct labeling, relevant task creation, and safe bookings. Negative signals occur for invalid actions, constraint violations, and risky commitments.

Terminal reward is computed by weighted components:
- Feasibility: 0.35
- Criticality: 0.30
- Violations: 0.20
- Efficiency: 0.15

Additional details:
- Constraint-overlap creation can yield strong penalty (for example -1.5).
- Bad reply commitments that conflict with constraints can incur around -1.0.
- Correctly handling critical emails/tasks and shock events improves criticality score.
- A small step-efficiency bonus rewards earlier high-quality commitment.

### Episode Structure

Reset -> iterative tool calls (up to MAX_STEPS) -> optional/manual commit (or forced commit at limit) -> day simulation -> terminal reward.

Operationally, the agent should inspect inbox/calendar/tasks early, triage critical items, create/adjust tasks and events, validate conflicts, then commit when plan quality is strong.

### Non-stationarity

- Phase 1: 9-5 profile, moderate meeting tolerance, often morning or balanced energy.
- Phase 2: 11-7 profile, morning no-work bias, stronger evening alignment.
- Phase 3: flexible work window with stronger family constraints in evening.

The schedule follows phase blocks but includes random surprise-phase episodes to prevent overfitting to fixed ordering.

### Failure Modes

| Failure mode | Typical impact | Reward/score effect |
|------|--------|-------|
| Reply commits into hidden constraint window | Locked conflict | Large negative step reward, violations increase |
| Event created over protected time | Hard schedule violation | Strong penalty and violation count increment |
| Moving non-movable event | Action failure | Negative step reward |
| Over-meeting the day | Low efficiency | Lower terminal efficiency component |
| Ignoring critical items | Low criticality coverage | Lower terminal criticality component |
| Overloading capacity | Infeasible plan | Lower terminal feasibility component |
| Invalid tool or bad IDs | Wasted step | Small negative shaping penalty |

## Quick Start

### Install

```bash
pip install fastapi "uvicorn[standard]" pydantic httpx websockets python-multipart
pip install git+https://huggingface.co/spaces/Krithikmk/daily-plan-env
```

### Run locally

```bash
# Start server
cd daily_plan_env/server
uvicorn app:app --host 0.0.0.0 --port 8000

# Open UI
open http://localhost:8000/web
```

### Use as RL environment

```python
import asyncio
from daily_plan_env.client import DailyPlanEnv
from daily_plan_env.models import DailyPlanAction


async def run_episode():
		async with DailyPlanEnv(base_url="http://localhost:8000") as env:
				obs, info = await env.reset()
				actions = [
						DailyPlanAction(tool="Email.list_recent", params={"time_window": "today", "filters": {"unread": True}}),
						DailyPlanAction(tool="Cal.list", params={"day": "today"}),
						DailyPlanAction(tool="Tasks.list", params={"filter": "open"}),
						DailyPlanAction(tool="Env.commit_plan", params={}),
				]
				for action in actions:
						obs, reward, done, info = await env.step(action)
						if done:
								break


asyncio.run(run_episode())
```

### Run inference

```bash
export HF_TOKEN=$HF_TOKEN
export API_BASE_URL=https://router.huggingface.co/v1
export MODEL_NAME=Qwen/Qwen2.5-72B-Instruct
export ENV_SERVER_URL=https://Krithikmk-daily-plan-env.hf.space
# Optional override (comma-separated): DAILY_PLAN_TASKS=basic_day_planning,constraint_aware_planning,adaptive_replanning
python inference.py
```

## API Reference

### POST /reset

Request:

```json
{
	"session_id": "optional-session-id",
	"task": "basic_day_planning"
}
```

Response:

```json
{
	"observation": {"...": "DailyPlanObservation"},
	"info": {"phase": "P1_9to5", "task": "basic_day_planning", "episode": 1, "session_id": "..."},
	"session_id": "..."
}
```

### GET /tasks

Returns the supported benchmark tasks and default task.

### GET /grade

Returns episode grade for a session using both compact and detailed schema:
- `summary`: `score`, `pass`
- `details`: feasibility, criticality, violations, efficiency, terminal_reward, cumulative_reward

Sessions are preserved after `done=true` and remain gradeable until explicit `/close`.

### POST /step

Request:

```json
{
	"session_id": "...",
	"action": {
		"tool": "Cal.create_event",
		"params": {"start": "10:00", "end": "11:00", "title": "Focus", "tags": ["focus"]}
	}
}
```

Response:

```json
{
	"observation": {"...": "DailyPlanObservation"},
	"reward": 0.15,
	"done": false,
	"info": {"step": 3, "cumulative": 0.25}
}
```

### GET /state

Returns full hidden DailyPlanState for debugging/evaluation when session_id is provided as query parameter.

### WebSocket /ws

Protocol messages:
- Client -> Server: type in {reset, step, state, grade, close}, payload depends on type.
- Server -> Client: typed envelopes for reset/step/state/grade/close, plus error responses.

Each WebSocket connection is backed by an isolated environment session.

### GET /web

Serves an interactive, self-contained browser UI for manual play-through and debugging, including task selector and structured end-of-episode score modal.

## Benchmark Results

| Agent | Avg Score | Notes |
|------|--------|-------|
| Random | ~0.1 | Random tool calls |
| Rule-based | ~0.4 | Hardcoded strategy |
| LLM (Qwen2.5-72B) | ~0.6 | inference.py |

## What Skills This Environment Develops

1. **Constraint inference** - Agent must learn which slots are risky from delayed penalties.
2. **Irreversibility awareness** - Replies/bookings/commit create long-term consequences.
3. **Continual adaptation** - Policy must adjust as phase profile shifts.
4. **Multi-tool orchestration** - Useful chains across email, tasks, calendar, bookings.
5. **Shock handling** - Mid-episode urgency requires rapid replanning.

## License

MIT
