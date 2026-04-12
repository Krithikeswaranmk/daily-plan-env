"""Integration tests for task and grading endpoints."""

from fastapi.testclient import TestClient

from daily_plan_env.server.app import app


client = TestClient(app)


def test_tasks_endpoint_returns_three_tasks():
    r = client.get("/tasks")
    assert r.status_code == 200
    payload = r.json()
    assert isinstance(payload, dict)
    assert {"tasks", "total"}.issubset(set(payload.keys()))
    assert payload["total"] == 3
    tasks = payload["tasks"]
    names = {t["task_id"] for t in tasks}
    assert {"basic_day_planning", "constraint_aware_planning", "adaptive_replanning"} == names
    for task in tasks:
        assert {"task_id", "name", "difficulty", "description", "has_grader", "grader"}.issubset(set(task.keys()))
        assert task["id"] == task["task_id"]
        assert task["grade_endpoint"].startswith("/grade/")
        assert task["has_grader"] is True
        assert task["grader"]["method"] == "GET"
        assert task["grader"]["path"].startswith("/grade/")


def test_graders_endpoint_matches_tasks():
    tasks_resp = client.get("/tasks")
    graders_resp = client.get("/graders")

    assert tasks_resp.status_code == 200
    assert graders_resp.status_code == 200

    task_names = {t["task_id"] for t in tasks_resp.json()["tasks"]}
    grader_names = {g["task_id"] for g in graders_resp.json()["graders"]}
    assert task_names == grader_names
    assert {g["task_id"] for g in graders_resp.json()["tasks"]} == task_names


def test_reset_and_grade_email_triage():
    r = client.post("/reset", json={"task": "basic_day_planning"})
    assert r.status_code == 200
    payload = r.json()
    assert "observation" in payload
    assert "session_id" in payload
    session_id = payload["session_id"]

    s = client.post(
        "/step",
        json={
            "session_id": session_id,
            "action": {"tool": "Env.commit_plan", "params": {}},
        },
    )
    assert s.status_code == 200

    g = client.get("/grade", params={"session_id": session_id})
    assert g.status_code == 200
    data = g.json()
    assert data["task"] == "basic_day_planning"
    assert "summary" in data
    assert "details" in data
    assert set(data["summary"].keys()) == {"score", "pass"}
    assert {"feasibility", "criticality", "violations", "efficiency", "terminal_reward", "cumulative_reward"}.issubset(
        set(data["details"].keys())
    )
    assert 0.0 < data["summary"]["score"] < 1.0


def test_unknown_grade_task_returns_404():
    r = client.post("/grade/not_a_task")
    assert r.status_code == 404
    assert "error" in r.json()


def test_grade_endpoint_works_without_active_session():
    for task_name in [
        "basic_day_planning",
        "constraint_aware_planning",
        "adaptive_replanning",
    ]:
        r = client.post(f"/grade/{task_name}")
        assert r.status_code == 200
        data = r.json()
        assert data["task"] == task_name
        assert 0.0 < data["score"] < 1.0


def test_grade_get_endpoint_works_without_active_session():
    for task_name in [
        "basic_day_planning",
        "constraint_aware_planning",
        "adaptive_replanning",
    ]:
        r = client.get(f"/grade/{task_name}")
        assert r.status_code == 200
        data = r.json()
        assert data["task"] == task_name
        assert "summary" in data
        assert 0.0 < data["summary"]["score"] < 1.0


def test_step_endpoint_contract():
    reset_data = client.post("/reset", json={"task": "basic_day_planning"}).json()
    sid = reset_data["session_id"]
    r = client.post(
        "/step",
        json={
            "session_id": sid,
            "action": {"tool": "Email.list_recent", "params": {"time_window": "today"}},
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert "observation" in data
    assert "reward" in data
    assert "done" in data
    assert "info" in data
