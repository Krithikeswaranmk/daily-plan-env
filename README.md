# Daily Plan Synthesis - OpenEnv Environment
## Meta x Hugging Face OpenEnv Hackathon Submission

[![OpenEnv](https://img.shields.io/badge/OpenEnv-Compatible-6366f1)](https://github.com/meta-pytorch/OpenEnv)
[![License](https://img.shields.io/badge/license-MIT-22c55e)](LICENSE)

A POMDP-based reinforcement learning environment where an AI agent learns to synthesize feasible, constraint-aware daily plans under partial observability, irreversible actions, and non-stationary user preferences.

The benchmark now includes three explicit tasks: `basic_day_planning`, `constraint_aware_planning`, and `adaptive_replanning`.

## What the Agent Learns

An agent trained on this environment develops the ability to:
- Infer hidden constraints from patterns of penalties (for example, late slots that repeatedly fail)
- Chain multi-tool workflows across email -> calendar -> tasks -> bookings -> commit
- Handle irreversibility by deciding when to commit resources versus gathering more information
- Adapt to preference drift as user schedule and preferences change across episodes
- React to shock events through mid-episode replanning

## Quick Links

- Live Demo: https://Krithikmk-daily-plan-env.hf.space/web
- API Docs: https://Krithikmk-daily-plan-env.hf.space/docs
- Environment Docs: [daily_plan_env/README.md](daily_plan_env/README.md)

## Setup

```bash
# Install runtime dependencies
pip install fastapi "uvicorn[standard]" pydantic httpx websockets python-multipart

# Local development
cd daily_plan_env/server
pip install -r requirements.txt
uvicorn app:app --reload --port 8000

# Run inference
export HF_TOKEN=your_token
export MODEL_NAME=Qwen/Qwen2.5-72B-Instruct
python inference.py
```

## Validation

```bash
# Verify all files present and importable
python verify_setup.py

# Run tests
pytest daily_plan_env/server/test_daily_plan_environment.py -v
pytest daily_plan_env/server/test_tasks.py -v

# Optional submission helper (Windows)
python validate_submission.py https://Krithikmk-daily-plan-env.hf.space .
```

## Directory Structure

```text
daily-plan-env/
├── inference.py              # Hackathon inference script
├── my_env_v4.py              # Compatibility shim
├── verify_setup.py           # Setup verification
├── daily_plan_env/           # OpenEnv package
│   ├── models.py             # Action/Observation/State models
│   ├── client.py             # Python client
│   ├── openenv.yaml          # Manifest
│   └── server/
│       ├── app.py            # FastAPI server
│       ├── daily_plan_environment.py
│       ├── test_daily_plan_environment.py
│       ├── test_tasks.py
│       └── Dockerfile
└── README.md
```
