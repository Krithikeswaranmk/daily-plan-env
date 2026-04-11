---
title: Daily Plan Synthesis
emoji: "ðŸ—“ï¸"
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 8000
pinned: false
---

# Daily Plan Synthesis - OpenEnv Environment

## Meta x Hugging Face x Scaler OpenEnv Hackathon Submission

A POMDP-based reinforcement learning environment where an AI agent learns to
synthesize feasible, constraint-aware daily plans under partial observability,
irreversible actions, and non-stationary user preferences.

## Live Demo
- **Web UI:** https://huggingface.co/spaces/Krithikmk/daily-plan-env/web
- **API Docs:** https://huggingface.co/spaces/Krithikmk/daily-plan-env/docs
- **GitHub:** https://github.com/Krithikeswaranmk/daily-plan-env

## What the Agent Learns
- Infer hidden constraints from patterns of penalties
- Chain multi-tool workflows: Email -> Calendar -> Tasks -> Bookings -> Commit
- Handle irreversibility (booking a room, sending replies)
- Adapt to preference drift and day-load changes across episodes
- React to shock events through mid-episode replanning

## Environment Description

### Action Space
JSON object: `{"tool": "<tool_name>", "params": {...}}`

Available tools: Email.list_recent, Email.get, Email.add_label, Email.send_reply,
Cal.list, Cal.create_event, Cal.move_event, Tasks.list, Tasks.create, Tasks.update,
Bookings.search, Bookings.book, Env.get_tool_catalog, Env.commit_plan

### Observation Space
| Field | Type | Description |
|-------|------|-------------|
| emails | List[EmailItem] | Current inbox state |
| calendar_events | List[CalendarEvent] | Today's calendar |
| tasks | List[TaskItem] | Active task list |
| booking_options | List[BookingOption] | Available bookings |
| last_action_result | str | Result of last action |
| committed | bool | Whether plan is committed |
| step | int | Current step (0-18) |
| day_load | str | light/medium/heavy |
| shock_event | Optional[str] | Surprise event (revealed at step 3+) |

### Reward Function
- Per-step: +0.05-0.15 for useful actions, -0.05-0.1 for errors/redundancy

**Terminal reward at commit (per task):**
- `basic_day_planning`: `0.5xfeasibility + 0.3xcriticality_emails + 0.1xhas_plan + 0.1xno_violations`
- `constraint_aware_planning`: `0.2xfeasibility + 0.45xcriticality + 0.35xno_violations`
- `adaptive_replanning`: `0.25xfeasibility + 0.35xcriticality + 0.25xno_violations + 0.15xshock_handled`

All scores normalized to **[0.0, 1.0]**. Retrieved via `GET /grade?session_id=<id>`.

### Tasks (Graded)
| Task ID | Difficulty | Max Steps | Description |
|---------|-----------|-----------|-------------|
| `basic_day_planning` | Easy | 12 | Build a valid plan from emails and tasks. No shock event. |
| `constraint_aware_planning` | Medium | 16 | Avoid hidden constraint windows + handle 2 critical emails. |
| `adaptive_replanning` | Hard | 20 | Handle a guaranteed mid-episode shock event under hidden constraints. |

## Setup

```bash
pip install fastapi "uvicorn[standard]" pydantic httpx websockets python-multipart

# Run server
uvicorn daily_plan_env.server.app:app --reload --port 8000

# Run inference
export HF_TOKEN=$HF_TOKEN
export MODEL_NAME=Qwen/Qwen2.5-72B-Instruct
export API_BASE_URL=https://router.huggingface.co/v1
export ENV_SERVER_URL=https://Krithikmk-daily-plan-env.hf.space
python inference.py
```

## Validation

```bash
python verify_setup.py
pytest daily_plan_env/server/test_daily_plan_environment.py -v
```


