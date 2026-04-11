---
title: Daily Plan Synthesis
emoji: 🗓️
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

* **Web UI:** https://krithikmk-daily-plan-env.hf.space/web
* **API Docs:** https://krithikmk-daily-plan-env.hf.space/docs
* **GitHub:** https://github.com/Krithikeswaranmk/daily-plan-env

## 3 Tasks

| Task ID | Difficulty | Description |
|---------|-----------|-------------|
| `basic_day_planning` | Easy | Build a valid plan. No shock event. |
| `constraint_aware_planning` | Medium | Avoid hidden constraints + 2 critical emails. |
| `adaptive_replanning` | Hard | Mid-episode shock + non-stationarity. |

## Key Endpoints

- `GET /health` - Health check
- `GET /tasks` - List all 3 tasks
- `POST /reset` - Start episode (`{"task": "basic_day_planning"}`)
- `POST /step` - Take action
- `GET /grade?session_id=...` - Get task score [0.0-1.0]
- `GET /web` - Interactive UI

## Setup

```bash
pip install fastapi "uvicorn[standard]" pydantic httpx websockets python-multipart
uvicorn daily_plan_env.server.app:app --port 8000
python inference.py
```

## Validation

```bash
python verify_setup.py
pytest daily_plan_env/server/test_daily_plan_environment.py -v
```

## Directory Structure
daily-plan-env/
├── openenv.yaml              # OpenEnv manifest (repo root)
├── Dockerfile                # Docker container definition
├── inference.py              # Hackathon inference script
├── README.md                 # This file
├── my_env_v4.py              # Compatibility shim
└── daily_plan_env/
├── models.py
├── client.py
├── tasks.py
├── openenv.yaml
└── server/
├── app.py
├── daily_plan_environment.py
└── Dockerfile
