from __future__ import annotations

import os
import sys

from fastapi.testclient import TestClient

# Add project root to path (works on Windows and Linux)
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from daily_plan_env.server.app import app
from daily_plan_env.server.daily_plan_environment import DailyPlanEnvironment


client = TestClient(app)


def test_task_catalog_shape():
    catalog = DailyPlanEnvironment.task_catalog()
    assert "default_task" in catalog
    assert "tasks" in catalog
    assert len(catalog["tasks"]) == 3


def test_reset_with_explicit_task():
    r = client.post("/reset", json={"task": "constraint_aware_planning"})
    assert r.status_code == 200
    data = r.json()
    assert data["info"]["task"] == "constraint_aware_planning"
    assert data["observation"]["task_name"] == "constraint_aware_planning"

    client.post("/close", json={"session_id": data["session_id"]})


def test_reset_with_invalid_task_returns_400():
    r = client.post("/reset", json={"task": "not_a_real_task"})
    assert r.status_code == 400
    assert "error" in r.json()


def test_tasks_endpoint_returns_three_tasks():
    r = client.get("/tasks")
    assert r.status_code == 200
    data = r.json()
    assert len(data["tasks"]) == 3
    names = {t["name"] for t in data["tasks"]}
    assert names == {
        "basic_day_planning",
        "constraint_aware_planning",
        "adaptive_replanning",
    }


def test_grade_available_after_done_until_close():
    reset = client.post("/reset", json={"task": "basic_day_planning"})
    assert reset.status_code == 200
    sid = reset.json()["session_id"]

    step = client.post(
        "/step",
        json={"session_id": sid, "action": {"tool": "Env.commit_plan", "params": {}}},
    )
    assert step.status_code == 200
    assert step.json()["done"] is True

    # Session must still be accessible for grading after done.
    grade = client.get("/grade", params={"session_id": sid})
    assert grade.status_code == 200
    g = grade.json()
    assert "summary" in g
    assert "details" in g
    assert "score" in g["summary"]
    assert "feasibility" in g["details"]

    state = client.get("/state", params={"session_id": sid})
    assert state.status_code == 200

    close = client.post("/close", json={"session_id": sid})
    assert close.status_code == 200

    missing_grade = client.get("/grade", params={"session_id": sid})
    assert missing_grade.status_code == 404


def test_grade_schema_has_summary_and_details():
    reset = client.post("/reset", json={"task": "adaptive_replanning"})
    sid = reset.json()["session_id"]

    client.post(
        "/step",
        json={"session_id": sid, "action": {"tool": "Env.commit_plan", "params": {}}},
    )
    grade = client.get("/grade", params={"session_id": sid})
    assert grade.status_code == 200

    data = grade.json()
    assert set(data["summary"].keys()) == {"score", "pass"}
    assert {"feasibility", "criticality", "violations", "efficiency", "terminal_reward", "cumulative_reward"}.issubset(
        set(data["details"].keys())
    )

    client.post("/close", json={"session_id": sid})
