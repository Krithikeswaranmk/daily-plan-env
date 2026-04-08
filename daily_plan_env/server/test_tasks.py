"""Integration tests for task and grading endpoints."""

from fastapi.testclient import TestClient

from daily_plan_env.server.app import app


client = TestClient(app)


def test_tasks_endpoint_returns_three_tasks():
    r = client.get("/tasks")
    assert r.status_code == 200
    tasks = r.json()
    assert isinstance(tasks, list)
    assert len(tasks) >= 3
    names = {t["name"] for t in tasks}
    assert {"email_triage", "task_and_triage", "full_daily_plan"}.issubset(names)


def test_reset_and_grade_email_triage():
    r = client.post("/reset")
    assert r.status_code == 200
    payload = r.json()
    assert "observation" in payload

    g = client.post("/grade/email_triage")
    assert g.status_code == 200
    data = g.json()
    assert data["task"] == "email_triage"
    assert 0.0 <= data["score"] <= 1.0
    assert data["difficulty"] == "easy"


def test_unknown_grade_task_returns_404():
    r = client.post("/grade/not_a_task")
    assert r.status_code == 404
    assert "error" in r.json()


def test_step_endpoint_contract():
    client.post("/reset")
    r = client.post(
        "/step",
        json={"tool": "Email.list_recent", "params": {"time_window": "today"}},
    )
    assert r.status_code == 200
    data = r.json()
    assert "observation" in data
    assert "reward" in data
    assert "done" in data
    assert "info" in data
