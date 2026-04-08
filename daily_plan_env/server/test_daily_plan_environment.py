"""Tests for Daily Plan Synthesis environment."""

import asyncio

import pytest

from daily_plan_env.models import DailyPlanAction, DailyPlanObservation, DailyPlanState
from daily_plan_env.server.daily_plan_environment import DailyPlanEnvironment


@pytest.fixture
def env():
    return DailyPlanEnvironment()


def run(coro):
    return asyncio.run(coro)


def test_reset_returns_observation(env):
    obs, info = run(env.reset())
    assert isinstance(obs, DailyPlanObservation)
    assert isinstance(info, dict)
    assert len(obs.emails) >= 5
    assert len(obs.tasks) >= 4
    assert len(obs.calendar_events) >= 2


def test_step_email_list(env):
    run(env.reset())
    action = DailyPlanAction(tool="Email.list_recent", params={"time_window": "today"})
    obs, reward, done, info = run(env.step(action))
    assert isinstance(obs, DailyPlanObservation)
    assert reward >= 0
    assert done is False


def test_step_unknown_tool(env):
    run(env.reset())
    action = DailyPlanAction(tool="Unknown.tool", params={})
    obs, reward, done, info = run(env.step(action))
    assert reward < 0
    assert "ERROR" in obs.last_action_result


def test_step_commit_ends_episode(env):
    run(env.reset())
    action = DailyPlanAction(tool="Env.commit_plan", params={})
    obs, reward, done, info = run(env.step(action))
    assert done is True
    assert obs.committed is True


def test_state_after_steps(env):
    run(env.reset())
    run(env.step(DailyPlanAction(tool="Email.list_recent", params={})))
    run(env.step(DailyPlanAction(tool="Tasks.list", params={"filter": "critical"})))
    state = run(env.state())
    assert isinstance(state, DailyPlanState)
    assert state.step_count == 2


def test_reward_for_critical_task(env):
    run(env.reset())
    obs, _, _, _ = run(env.step(DailyPlanAction(tool="Tasks.list", params={"filter": "critical"})))
    critical = [t for t in obs.tasks if t.priority == "critical"]
    if critical:
        task_id = critical[0].task_id
        _, reward, _, _ = run(
            env.step(
                DailyPlanAction(
                    tool="Tasks.update",
                    params={"task_id": task_id, "fields": {"status": "done"}},
                )
            )
        )
        assert reward >= 0.2


def test_graders_return_valid_scores(env):
    from daily_plan_env.tasks import TASKS

    run(env.reset())
    state = run(env.state())
    for task in TASKS:
        score = task.grader(state)
        assert 0.0 <= score <= 1.0, f"Task {task.name} returned score {score} out of range"


def test_full_episode_run(env):
    """Run a complete episode and verify end-to-end stepping works."""
    obs, _ = run(env.reset())
    total_reward = 0.0
    steps = 0
    for _ in range(18):
        action = DailyPlanAction(tool="Email.list_recent", params={"time_window": "today"})
        obs, reward, done, info = run(env.step(action))
        total_reward += reward
        steps += 1
        if done:
            break
    assert steps > 0
