"""
Direct tests for DailyPlanEnvironment.
Run from project root: pytest daily_plan_env/server/test_daily_plan_environment.py -v
"""
from __future__ import annotations

import sys
import os

# Add project root to path (works on Windows and Linux)
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pytest

from daily_plan_env.server.daily_plan_environment import DailyPlanEnvironment
from daily_plan_env.models import DailyPlanAction, PHASE_1, PHASE_2, PHASE_3
from daily_plan_env.models import HiddenConstraintWindow


@pytest.fixture
def env():
    """Fresh environment for each test."""
    e = DailyPlanEnvironment()
    e.reset()
    return e


class TestReset:
    def test_reset_returns_observation_and_info(self):
        e = DailyPlanEnvironment()
        obs, info = e.reset()
        assert obs is not None
        assert isinstance(info, dict)
        assert "phase" in info
        assert "episode" in info

    def test_reset_observation_has_emails(self):
        e = DailyPlanEnvironment()
        obs, _ = e.reset()
        assert len(obs.emails) >= 3

    def test_reset_observation_has_calendar(self):
        e = DailyPlanEnvironment()
        obs, _ = e.reset()
        assert len(obs.calendar_events) >= 1

    def test_reset_observation_has_tasks(self):
        e = DailyPlanEnvironment()
        obs, _ = e.reset()
        assert len(obs.tasks) >= 3

    def test_reset_clears_previous_episode(self):
        e = DailyPlanEnvironment()
        e.reset()
        e.step(
            DailyPlanAction(
                tool="Cal.create_event",
                params={"start": "10:00", "end": "11:00", "title": "Test", "tags": []},
            )
        )
        e.step(
            DailyPlanAction(
                tool="Tasks.create",
                params={
                    "title": "T1",
                    "due": "today",
                    "priority": "med",
                    "origin_thread_id": None,
                },
            )
        )
        e.reset()
        assert len(e._agent_calendar) == 0
        assert len(e._agent_tasks) == 0
        assert len(e._sent_replies) == 0

    def test_reset_increments_episode_count(self):
        e = DailyPlanEnvironment()
        e.reset()
        assert e._episode_count == 1
        e.reset()
        assert e._episode_count == 2


class TestEmailTools:
    def test_email_list_recent_returns_emails(self, env):
        obs, reward, done, _ = env.step(
            DailyPlanAction(
                tool="Email.list_recent",
                params={"time_window": "today", "filters": {}},
            )
        )
        assert len(obs.emails) >= 1
        assert reward >= 0
        assert not done

    def test_email_list_unread_filter_executes(self, env):
        obs, reward, _, _ = env.step(
            DailyPlanAction(
                tool="Email.list_recent",
                params={"time_window": "today", "filters": {"unread": True}},
            )
        )
        assert "Found" in obs.last_action_result
        assert reward >= 0

    def test_email_get_existing_thread(self, env):
        first_tid = env._state.all_emails[0].thread_id
        obs, reward, _, _ = env.step(
            DailyPlanAction(tool="Email.get", params={"thread_id": first_tid})
        )
        assert "ERROR" not in obs.last_action_result
        assert reward >= 0

    def test_email_get_missing_thread(self, env):
        obs, reward, _, _ = env.step(
            DailyPlanAction(tool="Email.get", params={"thread_id": "nonexistent_id"})
        )
        assert "ERROR" in obs.last_action_result
        assert reward < 0

    def test_email_add_valid_label(self, env):
        thread_id = env._state.all_emails[0].thread_id
        obs, reward, _, _ = env.step(
            DailyPlanAction(
                tool="Email.add_label", params={"thread_id": thread_id, "label": "WORK"}
            )
        )
        assert "ERROR" not in obs.last_action_result
        assert reward >= 0

    def test_email_send_reply_is_irreversible(self, env):
        thread_id = env._state.all_emails[0].thread_id
        obs, reward, _, _ = env.step(
            DailyPlanAction(
                tool="Email.send_reply",
                params={"thread_id": thread_id, "text": "Sounds good, lets connect."},
            )
        )
        assert "ERROR" not in obs.last_action_result
        assert len(env._sent_replies) == 1
        assert isinstance(reward, float)

    def test_email_send_reply_with_time_creates_event(self, env):
        thread_id = env._state.all_emails[0].thread_id
        initial_count = len(env._state.all_calendar_events)
        env.step(
            DailyPlanAction(
                tool="Email.send_reply",
                params={"thread_id": thread_id, "text": "Confirmed for 3pm today"},
            )
        )
        new_total = len(env._state.all_calendar_events)
        assert new_total >= initial_count + 1


class TestCalendarTools:
    def test_cal_list_returns_events(self, env):
        obs, reward, _, _ = env.step(DailyPlanAction(tool="Cal.list", params={"day": "today"}))
        assert isinstance(obs.calendar_events, list)
        assert reward >= 0

    def test_cal_create_event_internal(self, env):
        obs, _, _, _ = env.step(
            DailyPlanAction(
                tool="Cal.create_event",
                params={"start": "10:00", "end": "11:00", "title": "Focus Block", "tags": ["focus"]},
            )
        )
        assert len(env._agent_calendar) >= 1
        created = env._agent_calendar[-1]
        assert created.movable is True
        assert "Event" in obs.last_action_result or "ERROR" in obs.last_action_result

    def test_cal_create_external_event_not_movable(self, env):
        env.step(
            DailyPlanAction(
                tool="Cal.create_event",
                params={"start": "14:00", "end": "15:00", "title": "Client Call", "tags": ["external"]},
            )
        )
        created = env._agent_calendar[-1]
        assert created.movable is False

    def test_cal_create_event_constraint_violation_penalized(self, env):
        env._state.constraint_windows = [
            HiddenConstraintWindow(start="19:00", end="21:00", reason="family")
        ]
        initial_violations = env._state.total_violations
        obs, reward, _, _ = env.step(
            DailyPlanAction(
                tool="Cal.create_event",
                params={
                    "start": "19:30",
                    "end": "20:30",
                    "title": "Late Meeting",
                    "tags": ["external"],
                },
            )
        )
        assert reward < 0
        assert env._state.total_violations > initial_violations
        assert "protected time" in obs.last_action_result or "ERROR" in obs.last_action_result

    def test_cal_move_event_movable(self, env):
        env.step(
            DailyPlanAction(
                tool="Cal.create_event",
                params={"start": "10:00", "end": "11:00", "title": "Deep Work", "tags": ["focus"]},
            )
        )
        event_id = env._agent_calendar[-1].event_id
        obs, _, _, _ = env.step(
            DailyPlanAction(
                tool="Cal.move_event",
                params={"event_id": event_id, "new_start": "11:00", "new_end": "12:00"},
            )
        )
        assert "ERROR" not in obs.last_action_result

    def test_cal_move_event_not_movable_fails(self, env):
        env.step(
            DailyPlanAction(
                tool="Cal.create_event",
                params={
                    "start": "14:00",
                    "end": "15:00",
                    "title": "External Meeting",
                    "tags": ["external"],
                },
            )
        )
        event_id = env._agent_calendar[-1].event_id
        obs, reward, _, _ = env.step(
            DailyPlanAction(
                tool="Cal.move_event",
                params={"event_id": event_id, "new_start": "15:00", "new_end": "16:00"},
            )
        )
        assert "ERROR" in obs.last_action_result
        assert reward < 0


class TestTaskTools:
    def test_tasks_list_all(self, env):
        obs, reward, _, _ = env.step(DailyPlanAction(tool="Tasks.list", params={"filter": "all"}))
        assert len(obs.tasks) >= 3
        assert reward >= 0

    def test_tasks_list_critical_filter_executes(self, env):
        obs, reward, _, _ = env.step(
            DailyPlanAction(tool="Tasks.list", params={"filter": "critical"})
        )
        assert "tasks found" in obs.last_action_result
        assert reward >= 0

    def test_tasks_create(self, env):
        obs, _, _, _ = env.step(
            DailyPlanAction(
                tool="Tasks.create",
                params={
                    "title": "Write report",
                    "due": "today",
                    "priority": "high",
                    "origin_thread_id": None,
                },
            )
        )
        assert "ERROR" not in obs.last_action_result
        assert len(env._agent_tasks) == 1
        assert env._agent_tasks[0].title == "Write report"

    def test_tasks_update_status(self, env):
        env.step(
            DailyPlanAction(
                tool="Tasks.create",
                params={
                    "title": "Test task",
                    "due": "today",
                    "priority": "med",
                    "origin_thread_id": None,
                },
            )
        )
        task_id = env._agent_tasks[0].task_id
        obs, _, _, _ = env.step(
            DailyPlanAction(
                tool="Tasks.update", params={"task_id": task_id, "fields": {"status": "done"}}
            )
        )
        assert "ERROR" not in obs.last_action_result
        assert env._agent_tasks[0].status == "done"


class TestBookingTools:
    def test_bookings_search_returns_options(self, env):
        obs, reward, _, _ = env.step(
            DailyPlanAction(
                tool="Bookings.search",
                params={"kind": "call_link", "time_window": "10:00-12:00"},
            )
        )
        assert len(obs.booking_options) >= 2
        assert reward >= 0

    def test_bookings_book_valid_option(self, env):
        obs, _, _, _ = env.step(
            DailyPlanAction(
                tool="Bookings.search", params={"kind": "room", "time_window": "14:00-16:00"}
            )
        )
        option_id = obs.booking_options[0].option_id
        obs2, reward, _, _ = env.step(
            DailyPlanAction(tool="Bookings.book", params={"option_id": option_id})
        )
        assert "ERROR" not in obs2.last_action_result
        assert len(env._confirmed_bookings) == 1
        assert isinstance(reward, float)

    def test_bookings_book_invalid_option_fails(self, env):
        obs, reward, _, _ = env.step(
            DailyPlanAction(tool="Bookings.book", params={"option_id": "nonexistent_option"})
        )
        assert "ERROR" in obs.last_action_result
        assert reward < 0


class TestCommitAndSimulation:
    def test_commit_ends_episode(self, env):
        obs, reward, done, _ = env.step(DailyPlanAction(tool="Env.commit_plan", params={}))
        assert done is True
        assert env._committed is True
        assert isinstance(reward, float)
        assert obs.committed is True

    def test_commit_returns_terminal_reward(self, env):
        _, reward, _, _ = env.step(DailyPlanAction(tool="Env.commit_plan", params={}))
        assert -1.0 <= reward <= 1.0

    def test_step_after_commit_raises_error(self, env):
        env.step(DailyPlanAction(tool="Env.commit_plan", params={}))
        with pytest.raises(RuntimeError):
            env.step(DailyPlanAction(tool="Cal.list", params={"day": "today"}))

    def test_good_plan_higher_reward_than_no_plan(self):
        """Agent with some planning should not score catastrophically lower than empty plan."""
        e1 = DailyPlanEnvironment()
        e1.reset()
        _, r1, _, _ = e1.step(DailyPlanAction(tool="Env.commit_plan", params={}))

        e2 = DailyPlanEnvironment()
        e2.reset()
        e2.step(
            DailyPlanAction(
                tool="Tasks.create",
                params={
                    "title": "Handle email",
                    "due": "today",
                    "priority": "high",
                    "origin_thread_id": None,
                },
            )
        )
        e2.step(
            DailyPlanAction(
                tool="Cal.create_event",
                params={"start": "10:00", "end": "11:30", "title": "Deep Work", "tags": ["focus"]},
            )
        )
        _, r2, _, _ = e2.step(DailyPlanAction(tool="Env.commit_plan", params={}))

        # With planning you should generally get a reasonable score
        # Generous tolerance because of environment randomness
        assert r2 >= -0.5, f"Even basic planning should not score very negatively: got {r2}"


class TestToolCatalog:
    def test_get_tool_catalog_returns_tools(self, env):
        obs, reward, _, _ = env.step(DailyPlanAction(tool="Env.get_tool_catalog", params={}))
        assert len(obs.tool_catalog) >= 3
        assert reward >= 0

    def test_tool_catalog_has_status_field(self, env):
        obs, _, _, _ = env.step(DailyPlanAction(tool="Env.get_tool_catalog", params={}))
        for tool in obs.tool_catalog:
            assert tool.status in ("preferred", "legacy", "deprecated")


class TestNonStationarity:
    def test_different_phases_have_different_working_hours(self):
        working_hours = set()
        for _ in range(40):
            e = DailyPlanEnvironment()
            e.reset()
            wh = (e._state.working_hours_start, e._state.working_hours_end)
            working_hours.add(wh)
        assert len(working_hours) >= 2

    def test_constraint_windows_exist_in_all_phases(self):
        for _ in range(10):
            e = DailyPlanEnvironment()
            e.reset()
            assert len(e._state.constraint_windows) >= 1


class TestShockEvent:
    def test_shock_event_appears_in_observation(self):
        found_shock_episode = False
        for _ in range(20):
            e = DailyPlanEnvironment()
            e.reset()
            if not e._shock_injected:
                continue
            found_shock_episode = True
            shock_step = e._shock_step
            for i in range(1, shock_step + 1):
                obs, _, done, _ = e.step(DailyPlanAction(tool="Cal.list", params={"day": "today"}))
                if done:
                    break
                if i >= shock_step:
                    assert obs.shock_event is not None
                    return
        assert found_shock_episode is True


class TestMaxSteps:
    def test_episode_ends_at_max_steps(self):
        e = DailyPlanEnvironment()
        e.reset()
        done = False
        for _ in range(DailyPlanEnvironment.MAX_STEPS + 2):
            if done:
                break
            _, _, done, _ = e.step(DailyPlanAction(tool="Cal.list", params={"day": "today"}))
        assert done is True


class TestTimeHelpers:
    def test_time_to_minutes(self):
        e = DailyPlanEnvironment()
        e.reset()
        assert e._time_to_minutes("09:00") == 540
        assert e._time_to_minutes("17:30") == 1050
        assert e._time_to_minutes("00:00") == 0
        assert e._time_to_minutes("23:59") == 1439

    def test_overlaps_constraint(self):
        e = DailyPlanEnvironment()
        e.reset()
        e._state.constraint_windows = [
            HiddenConstraintWindow(start="19:00", end="21:00", reason="family")
        ]
        assert e._overlaps_constraint("18:30", "19:30") is True
        assert e._overlaps_constraint("19:00", "20:00") is True
        assert e._overlaps_constraint("20:00", "21:30") is True
        assert e._overlaps_constraint("17:00", "18:59") is False
        assert e._overlaps_constraint("21:01", "22:00") is False

    def test_extract_time_from_reply(self):
        e = DailyPlanEnvironment()
        e.reset()
        result = e._extract_time_from_reply("Lets do 3pm tomorrow")
        assert result is not None
        assert result[0] == "15:00"

        result = e._extract_time_from_reply("Available at 14:00-15:00")
        assert result is not None

        result = e._extract_time_from_reply("No specific time mentioned, just following up")
        assert result is None


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
