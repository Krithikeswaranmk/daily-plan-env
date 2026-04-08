from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any, Dict, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

# Dual import pattern
try:
		from ..models import DailyPlanAction, DailyPlanObservation, DailyPlanState
		from .daily_plan_environment import DailyPlanEnvironment
except ImportError:
		from models import DailyPlanAction, DailyPlanObservation, DailyPlanState
		from daily_plan_environment import DailyPlanEnvironment


# Global session registry
# Key: session_id (str), Value: DailyPlanEnvironment instance
_sessions: Dict[str, DailyPlanEnvironment] = {}
def _get_or_create_session(session_id: str) -> DailyPlanEnvironment:
		"""Get existing session or create new one."""
		if session_id not in _sessions:
				_sessions[session_id] = DailyPlanEnvironment()
		return _sessions[session_id]


def _remove_session(session_id: str) -> None:
		_sessions.pop(session_id, None)


app = FastAPI(
		title="Daily Plan Synthesis Environment",
		description="OpenEnv POMDP environment for daily plan synthesis agent training",
		version="1.0.0",
)

app.add_middleware(
		CORSMiddleware,
		allow_origins=["*"],
		allow_methods=["*"],
		allow_headers=["*"],
)


@app.get("/health")
async def health() -> Dict[str, Any]:
		return {"status": "healthy", "active_sessions": len(_sessions)}


@app.post("/reset")
async def reset(body: dict = {}) -> Dict[str, Any]:
		"""
		HTTP reset endpoint. Creates a new session and resets the environment.
		Body can optionally include {"session_id": "..."}.
		"""
		import uuid

		session_id = body.get("session_id", str(uuid.uuid4()))
		task_name = body.get("task")
		env = _get_or_create_session(session_id)
		try:
				obs, info = env.reset(task=task_name)
		except ValueError as e:
				return JSONResponse(status_code=400, content={"error": str(e)})
		return {
				"observation": obs.model_dump(),
				"info": {**info, "session_id": session_id},
				"session_id": session_id,
		}


@app.post("/step")
async def step_http(body: dict) -> Any:
		"""
		HTTP step endpoint.
		Body must include: {"session_id": "...", "action": {"tool": "...", "params": {...}}}
		"""
		session_id = body.get("session_id")
		if not session_id or session_id not in _sessions:
				return JSONResponse(
						status_code=400,
						content={"error": "Invalid or missing session_id. Call /reset first."},
				)

		action_data = body.get("action", {})
		action = DailyPlanAction(**action_data)
		env = _sessions[session_id]

		try:
				obs, reward, done, info = env.step(action)
		except RuntimeError as e:
				return JSONResponse(status_code=400, content={"error": str(e)})

		return {
				"observation": obs.model_dump(),
				"reward": reward,
				"done": done,
				"info": info,
		}


@app.get("/state")
async def state_http(session_id: str) -> Any:
		"""Return full hidden state for debugging. Requires session_id as query param."""
		if session_id not in _sessions:
				return JSONResponse(status_code=404, content={"error": "Session not found"})
		env = _sessions[session_id]
		return env.state().model_dump()


@app.get("/tasks")
async def tasks_http() -> Dict[str, Any]:
		"""List supported curriculum tasks."""
		return DailyPlanEnvironment.task_catalog()


@app.get("/grade")
async def grade_http(session_id: str) -> Any:
		"""Return final grade for an episode; session remains until /close."""
		if session_id not in _sessions:
				return JSONResponse(status_code=404, content={"error": "Session not found"})
		env = _sessions[session_id]
		return env.grade_episode()


@app.post("/close")
async def close_http(body: dict = {}) -> Dict[str, str]:
		"""Close a session and free its resources."""
		session_id = body.get("session_id", "")
		_remove_session(session_id)
		return {"closed": session_id}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
		"""
		WebSocket endpoint implementing OpenEnv protocol.
		"""
		await websocket.accept()
		import uuid

		session_id = str(uuid.uuid4())
		env = DailyPlanEnvironment()
		_sessions[session_id] = env

		try:
				while True:
						raw = await websocket.receive_text()
						msg = json.loads(raw)
						msg_type = msg.get("type")
						payload = msg.get("payload", {})

						if msg_type == "reset":
								task_name = payload.get("task") if isinstance(payload, dict) else None
								obs, info = env.reset(task=task_name)
								await websocket.send_text(
										json.dumps(
												{
														"type": "reset",
														"observation": obs.model_dump(),
														"info": {**info, "session_id": session_id},
												}
										)
								)

						elif msg_type == "step":
								try:
										action = DailyPlanAction(**payload)
										obs, reward, done, info = env.step(action)
										await websocket.send_text(
												json.dumps(
														{
																"type": "step",
																"observation": obs.model_dump(),
																"reward": reward,
																"done": done,
																"info": info,
														}
												)
										)
								except Exception as e:
										await websocket.send_text(
												json.dumps(
														{
																"type": "error",
																"message": str(e),
														}
												)
										)

						elif msg_type == "state":
								await websocket.send_text(
										json.dumps(
												{
														"type": "state",
														"state": env.state().model_dump(),
												}
										)
								)

						elif msg_type == "grade":
								await websocket.send_text(
										json.dumps(
												{
														"type": "grade",
														"grade": env.grade_episode(),
												}
										)
								)

						elif msg_type == "close":
								await websocket.send_text(json.dumps({"type": "close", "closed": True}))
								break

						else:
								await websocket.send_text(
										json.dumps(
												{
														"type": "error",
														"message": f"Unknown message type: {msg_type}. Use reset/step/state/grade/close.",
												}
										)
								)

		except WebSocketDisconnect:
				pass
		except Exception as e:
				try:
						await websocket.send_text(json.dumps({"type": "error", "message": str(e)}))
				except Exception:
						pass
		finally:
					_remove_session(session_id)


@app.get("/web", response_class=HTMLResponse)
async def web_ui() -> HTMLResponse:
		"""Serve a full interactive web UI for the Daily Plan Synthesis environment."""
		html_content = """<!DOCTYPE html>
<html lang=\"en\">
<head>
	<meta charset=\"UTF-8\">
	<meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">
	<title>Daily Plan Synthesis - OpenEnv</title>
	<style>
		*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
		:root {
			--bg: #0f1117; --surface: #1a1d27; --surface2: #252836;
			--accent: #6366f1; --accent-light: #818cf8;
			--success: #22c55e; --warning: #f59e0b; --error: #ef4444;
			--text: #e2e8f0; --text-muted: #94a3b8; --border: #2d3148;
			--external-event: #7c3aed; --internal-event: #1d4ed8;
			--constraint-bg: rgba(239,68,68,0.15);
		}
		body { background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, \"Segoe UI\", sans-serif; font-size: 14px; min-height: 100vh; }
		.app-header { background: var(--surface); border-bottom: 1px solid var(--border); padding: 12px 20px; display: flex; align-items: center; justify-content: space-between; }
		.app-header h1 { font-size: 16px; font-weight: 700; color: var(--accent-light); }
		.status-chips { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
		.chip { padding: 4px 10px; border-radius: 20px; font-size: 12px; font-weight: 600; }
		.chip-step { background: var(--surface2); color: var(--text-muted); }
		.chip-phase { background: rgba(99,102,241,0.2); color: var(--accent-light); }
		.chip-load { background: rgba(245,158,11,0.2); color: var(--warning); }
		.main-grid { display: grid; grid-template-columns: 30% 40% 30%; height: calc(100vh - 56px); overflow: hidden; }
		.panel { border-right: 1px solid var(--border); display: flex; flex-direction: column; overflow: hidden; }
		.panel:last-child { border-right: none; }
		.panel-header { padding: 10px 14px; background: var(--surface); border-bottom: 1px solid var(--border); font-weight: 600; font-size: 13px; color: var(--accent-light); flex-shrink: 0; }
		.panel-body { flex: 1; overflow-y: auto; padding: 10px; }
		.email-card { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; margin-bottom: 8px; cursor: pointer; transition: border-color 0.15s; }
		.email-card:hover { border-color: var(--accent); }
		.email-card.unread { border-left: 3px solid var(--accent); }
		.email-meta { display: flex; align-items: center; gap: 6px; margin-bottom: 4px; }
		.role-badge { font-size: 10px; font-weight: 700; padding: 2px 6px; border-radius: 4px; text-transform: uppercase; }
		.role-boss { background: rgba(239,68,68,0.2); color: var(--error); }
		.role-family { background: rgba(34,197,94,0.2); color: var(--success); }
		.role-colleague { background: rgba(99,102,241,0.2); color: var(--accent-light); }
		.role-unknown { background: var(--surface2); color: var(--text-muted); }
		.email-subject { font-size: 13px; font-weight: 500; margin-bottom: 3px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
		.email-snippet { font-size: 11px; color: var(--text-muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
		.email-labels { display: flex; gap: 4px; margin-top: 5px; flex-wrap: wrap; }
		.label-tag { font-size: 10px; padding: 1px 6px; border-radius: 3px; background: var(--surface2); color: var(--text-muted); }
		.label-CRITICAL { background: rgba(239,68,68,0.2); color: var(--error); }
		.label-WORK { background: rgba(99,102,241,0.2); color: var(--accent-light); }
		.label-SOCIAL { background: rgba(34,197,94,0.2); color: var(--success); }
		.calendar-timeline { position: relative; margin-bottom: 14px; }
		.cal-hour { display: flex; align-items: flex-start; min-height: 36px; border-top: 1px solid var(--border); }
		.cal-hour-label { width: 42px; font-size: 10px; color: var(--text-muted); padding-top: 2px; flex-shrink: 0; }
		.cal-slots { flex: 1; position: relative; min-height: 36px; }
		.cal-event { position: absolute; left: 0; right: 4px; border-radius: 4px; padding: 2px 5px; font-size: 11px; font-weight: 500; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; z-index: 2; }
		.cal-event.external { background: rgba(124,58,237,0.7); border-left: 2px solid var(--external-event); }
		.cal-event.internal { background: rgba(29,78,216,0.6); border-left: 2px solid var(--internal-event); }
		.cal-event.busy { background: rgba(239,68,68,0.2); border-left: 2px solid var(--error); font-style: italic; color: var(--text-muted); }
		.task-item { background: var(--surface); border: 1px solid var(--border); border-radius: 6px; padding: 8px 10px; margin-bottom: 6px; }
		.task-header { display: flex; align-items: center; gap: 6px; margin-bottom: 3px; }
		.task-priority { font-size: 10px; font-weight: 700; padding: 1px 5px; border-radius: 3px; }
		.priority-critical { background: rgba(239,68,68,0.25); color: var(--error); }
		.priority-high { background: rgba(245,158,11,0.2); color: var(--warning); }
		.priority-med { background: rgba(99,102,241,0.2); color: var(--accent-light); }
		.priority-low { background: var(--surface2); color: var(--text-muted); }
		.task-title { font-size: 12px; font-weight: 500; }
		.task-effort-bar { height: 3px; background: var(--border); border-radius: 2px; margin-top: 5px; }
		.task-effort-fill { height: 100%; background: var(--accent); border-radius: 2px; transition: width 0.3s; }
		.action-form { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 12px; margin-bottom: 10px; }
		.form-row { margin-bottom: 8px; }
		.form-label { font-size: 11px; color: var(--text-muted); margin-bottom: 4px; display: block; }
		select, input[type=\"text\"], textarea {
			width: 100%; background: var(--surface2); border: 1px solid var(--border); color: var(--text);
			padding: 6px 8px; border-radius: 5px; font-size: 12px; outline: none;
		}
		select:focus, input:focus, textarea:focus { border-color: var(--accent); }
		textarea { resize: vertical; min-height: 60px; }
		.btn { display: inline-flex; align-items: center; justify-content: center; gap: 5px; padding: 7px 14px; border-radius: 6px; font-size: 13px; font-weight: 600; cursor: pointer; border: none; transition: opacity 0.15s; }
		.btn:hover { opacity: 0.85; }
		.btn-primary { background: var(--accent); color: white; width: 100%; }
		.btn-secondary { background: var(--surface2); color: var(--text); border: 1px solid var(--border); }
		.btn-sm { padding: 4px 10px; font-size: 11px; }
		.status-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 10px; }
		.stat-card { background: var(--surface); border: 1px solid var(--border); border-radius: 6px; padding: 8px 10px; }
		.stat-label { font-size: 10px; color: var(--text-muted); margin-bottom: 3px; }
		.stat-value { font-size: 18px; font-weight: 700; color: var(--accent-light); }
		.action-log { background: var(--surface); border: 1px solid var(--border); border-radius: 6px; overflow-y: auto; max-height: 220px; }
		.log-entry { padding: 6px 10px; border-bottom: 1px solid var(--border); font-size: 11px; }
		.log-entry:last-child { border-bottom: none; }
		.log-action { color: var(--accent-light); font-weight: 600; }
		.log-result { color: var(--text-muted); }
		.log-reward { color: var(--success); font-weight: 600; }
		.log-reward.neg { color: var(--error); }
		.shock-alert { background: rgba(239,68,68,0.15); border: 1px solid var(--error); border-radius: 6px; padding: 10px 12px; margin-bottom: 10px; display: none; }
		.shock-alert.visible { display: block; }
		.shock-alert-title { color: var(--error); font-weight: 700; font-size: 13px; margin-bottom: 3px; }
		.shock-alert-text { color: var(--text); font-size: 12px; }
		.modal-overlay { position: fixed; inset: 0; background: rgba(0,0,0,0.7); display: none; align-items: center; justify-content: center; z-index: 100; }
		.modal-overlay.visible { display: flex; }
		.modal { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 24px; max-width: 420px; width: 90%; }
		.modal-title { font-size: 18px; font-weight: 700; margin-bottom: 14px; color: var(--accent-light); }
		.score-row { display: flex; justify-content: space-between; align-items: center; padding: 7px 0; border-bottom: 1px solid var(--border); }
		.score-row:last-of-type { border-bottom: none; font-weight: 700; font-size: 16px; }
		.score-label { color: var(--text-muted); }
		.score-val { font-weight: 600; }
		@media (max-width: 768px) {
			.main-grid { grid-template-columns: 1fr; height: auto; }
			.panel { max-height: 50vh; }
			.app-header { flex-direction: column; align-items: flex-start; gap: 8px; }
		}
	</style>
</head>
<body>
<header class=\"app-header\">
	<h1>Daily Plan Synthesis - OpenEnv</h1>
	<div class=\"status-chips\">
		<select id="task-select" style="min-width:220px"></select>
		<span class="chip chip-phase" id="task-chip">Task: -</span>
		<span class=\"chip chip-phase\" id=\"phase-chip\">Phase: -</span>
		<span class=\"chip chip-step\" id=\"step-chip\">Step: 0/20</span>
		<span class=\"chip chip-load\" id=\"load-chip\">Load: -</span>
		<button class=\"btn btn-secondary btn-sm\" onclick=\"newEpisode()\">New Episode</button>
	</div>
</header>
<div class=\"main-grid\">
	<div class=\"panel\">
		<div class=\"panel-header\">Inbox</div>
		<div class=\"panel-body\" id=\"inbox-panel\"><div style=\"color:var(--text-muted);font-size:12px;text-align:center;margin-top:20px\">Loading...</div></div>
		<div class=\"panel-header\" style=\"border-top:1px solid var(--border)\">Tasks</div>
		<div class=\"panel-body\" style=\"max-height:35%\" id=\"tasks-panel\"></div>
	</div>
	<div class=\"panel\">
		<div class=\"panel-header\">Calendar</div>
		<div class=\"panel-body\">
			<div id=\"shock-alert\" class=\"shock-alert\">
				<div class=\"shock-alert-title\">SHOCK EVENT</div>
				<div class=\"shock-alert-text\" id=\"shock-text\"></div>
			</div>
			<div id=\"calendar-timeline\" class=\"calendar-timeline\"></div>
		</div>
	</div>
	<div class=\"panel\">
		<div class=\"panel-header\">Actions</div>
		<div class=\"panel-body\">
			<div class=\"status-grid\">
				<div class=\"stat-card\"><div class=\"stat-label\">Total Reward</div><div class=\"stat-value\" id=\"reward-display\">0.00</div></div>
				<div class=\"stat-card\"><div class=\"stat-label\">Violations</div><div class=\"stat-value\" id=\"violations-display\">0</div></div>
			</div>
			<div class=\"action-form\">
				<div class=\"form-row\">
					<label class=\"form-label\">Tool</label>
					<select id=\"tool-select\" onchange=\"updateParamFields()\">
						<optgroup label=\"Email\">
							<option value=\"Email.list_recent\">Email.list_recent</option>
							<option value=\"Email.get\">Email.get</option>
							<option value=\"Email.add_label\">Email.add_label</option>
							<option value=\"Email.send_reply\">Email.send_reply</option>
						</optgroup>
						<optgroup label=\"Calendar\">
							<option value=\"Cal.list\">Cal.list</option>
							<option value=\"Cal.create_event\">Cal.create_event</option>
							<option value=\"Cal.move_event\">Cal.move_event</option>
						</optgroup>
						<optgroup label=\"Tasks\">
							<option value=\"Tasks.list\">Tasks.list</option>
							<option value=\"Tasks.create\">Tasks.create</option>
							<option value=\"Tasks.update\">Tasks.update</option>
						</optgroup>
						<optgroup label=\"Bookings\">
							<option value=\"Bookings.search\">Bookings.search</option>
							<option value=\"Bookings.book\">Bookings.book</option>
						</optgroup>
						<optgroup label=\"Environment\">
							<option value=\"Env.get_tool_catalog\">Env.get_tool_catalog</option>
							<option value=\"Env.commit_plan\">Env.commit_plan</option>
						</optgroup>
					</select>
				</div>
				<div id=\"param-fields\"></div>
				<button class=\"btn btn-primary\" onclick=\"executeAction()\" id=\"exec-btn\">Execute</button>
			</div>
			<div class=\"panel-header\" style=\"background:transparent;padding-left:0;margin-bottom:6px\">Action Log</div>
			<div class=\"action-log\" id=\"action-log\">
				<div class=\"log-entry\" style=\"color:var(--text-muted)\">No actions yet. Start by listing emails or calendar.</div>
			</div>
		</div>
	</div>
</div>
<div class=\"modal-overlay\" id=\"score-modal\">
	<div class=\"modal\">
		<div class=\"modal-title\">Episode Complete</div>
		<div id=\"score-breakdown\"></div>
		<br>
		<button class=\"btn btn-primary\" id=\"start-new-episode-btn\">Start New Episode</button>
	</div>
</div>
<script>
	let sessionId = null;
	let totalReward = 0;
	let stepCount = 0;
	let violations = 0;
	let lastBookingOptions = [];
	let taskCatalog = [];
	let selectedTask = null;
	const BASE_URL = window.location.origin;

	window.onload = () => {
		loadTaskCatalog();
		const startBtn = document.getElementById('start-new-episode-btn');
		if (startBtn) {
			startBtn.addEventListener('click', () => {
				const scoreModal = document.getElementById('score-modal');
				if (scoreModal) scoreModal.classList.remove('visible');
				newEpisode();
			});
		}
		newEpisode();
		updateParamFields();
	};

	async function loadTaskCatalog() {
		const select = document.getElementById('task-select');
		if (!select) return;
		try {
			const resp = await fetch(BASE_URL + '/tasks');
			const data = await resp.json();
			taskCatalog = data.tasks || [];
			select.innerHTML = taskCatalog.map(t => `<option value="${t.name}">${t.name}</option>`).join('');
			selectedTask = data.default_task || (taskCatalog[0] && taskCatalog[0].name) || null;
			if (selectedTask) {
				select.value = selectedTask;
			}
			select.onchange = () => { selectedTask = select.value; };
		} catch (e) {
			select.innerHTML = '<option value="">(task list unavailable)</option>';
		}
	}

	async function newEpisode() {
		totalReward = 0; stepCount = 0; violations = 0; lastBookingOptions = [];
		const rewardDisplay = document.getElementById('reward-display');
		const violationsDisplay = document.getElementById('violations-display');
		const actionLog = document.getElementById('action-log');
		const shockAlert = document.getElementById('shock-alert');
		if (rewardDisplay) rewardDisplay.textContent = '0.00';
		if (violationsDisplay) violationsDisplay.textContent = '0';
		if (actionLog) actionLog.innerHTML = '<div class="log-entry" style="color:var(--text-muted)">New episode started.</div>';
		if (shockAlert) shockAlert.classList.remove('visible');
		const taskValue = (document.getElementById('task-select') || {}).value || selectedTask;
		const payload = taskValue ? {task: taskValue} : {};
		const resp = await fetch(BASE_URL + '/reset', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(payload)});
		const data = await resp.json();
		if (data.error) { alert(data.error); return; }
		sessionId = data.session_id;
		renderObservation(data.observation, data.info || {});
	}

	function renderObservation(obs, info) {
		stepCount = obs.step || stepCount;
		document.getElementById('step-chip').textContent = 'Step: ' + stepCount + '/20';
		document.getElementById('load-chip').textContent = 'Load: ' + (obs.day_load || '-');
		document.getElementById('task-chip').textContent = 'Task: ' + (obs.task_name || info.task || '-');
		if (info.phase) document.getElementById('phase-chip').textContent = 'Phase: ' + info.phase;
		renderInbox(obs.emails || []);
		renderTasks(obs.tasks || []);
		renderCalendar(obs.calendar_events || []);
		if (obs.shock_event) {
			document.getElementById('shock-text').textContent = obs.shock_event;
			document.getElementById('shock-alert').classList.add('visible');
		}
		if (obs.booking_options && obs.booking_options.length > 0) {
			lastBookingOptions = obs.booking_options;
		}
	}

	function renderInbox(emails) {
		const el = document.getElementById('inbox-panel');
		if (!emails.length) { el.innerHTML = '<div style="color:var(--text-muted);font-size:12px">No emails</div>'; return; }
		el.innerHTML = emails.map(e => `
			<div class="email-card ${e.unread?'unread':''}" onclick="quickGet('${e.thread_id}')">
				<div class="email-meta">
					<span class="role-badge role-${e.sender_role}">${e.sender_role}</span>
					${e.unread ? '<span style="width:7px;height:7px;border-radius:50%;background:var(--accent);display:inline-block"></span>' : ''}
					<span style="font-size:10px;color:var(--text-muted)">${e.thread_id}</span>
				</div>
				<div class="email-subject">${e.subject}</div>
				<div class="email-snippet">${e.snippet || ''}</div>
				<div class="email-labels">${(e.labels||[]).map(l=>`<span class="label-tag label-${l}">${l}</span>`).join('')}</div>
			</div>
		`).join('');
	}

	function renderTasks(tasks) {
		const el = document.getElementById('tasks-panel');
		if (!tasks.length) { el.innerHTML = '<div style="color:var(--text-muted);font-size:12px">No tasks</div>'; return; }
		const maxEff = Math.max(...tasks.map(t=>t.estimated_effort_hours), 0.1);
		el.innerHTML = tasks.map(t => `
			<div class="task-item">
				<div class="task-header">
					<span class="task-priority priority-${t.priority}">${String(t.priority).toUpperCase()}</span>
					<span class="task-title">${t.title}</span>
				</div>
				<div style="font-size:10px;color:var(--text-muted)">${t.due} · ${Number(t.estimated_effort_hours).toFixed(1)}h est · ${t.status}</div>
				<div class="task-effort-bar"><div class="task-effort-fill" style="width:${Math.min(100,(t.estimated_effort_hours/maxEff)*100)}%"></div></div>
			</div>
		`).join('');
	}

	function renderCalendar(events) {
		const el = document.getElementById('calendar-timeline');
		const START_H = 8; const END_H = 22; const HOUR_PX = 36;
		let html = '';
		for (let h = START_H; h < END_H; h++) {
			const label = (h < 12 ? h + 'am' : h === 12 ? '12pm' : (h-12) + 'pm');
			html += `<div class="cal-hour"><div class="cal-hour-label">${label}</div><div class="cal-slots" id="cal-h-${h}"></div></div>`;
		}
		el.innerHTML = html;
		events.forEach(ev => {
			const p1 = String(ev.start || '').split(':').map(Number);
			const p2 = String(ev.end || '').split(':').map(Number);
			if (p1.length !== 2 || p2.length !== 2 || Number.isNaN(p1[0]) || Number.isNaN(p2[0])) return;
			const sh = p1[0], sm = p1[1], eh = p2[0], em = p2[1];
			const heightMin = (eh - sh) * 60 + (em - sm);
			const slotEl = document.getElementById('cal-h-' + sh);
			if (!slotEl) return;
			const evDiv = document.createElement('div');
			evDiv.className = 'cal-event ' + (ev.is_hidden ? 'busy' : (ev.event_type === 'external' ? 'external' : 'internal'));
			evDiv.style.top = (sm / 60 * HOUR_PX) + 'px';
			evDiv.style.height = Math.max(20, (heightMin / 60 * HOUR_PX)) + 'px';
			evDiv.textContent = ev.title + ' ' + ev.start + '-' + ev.end;
			slotEl.appendChild(evDiv);
		});
	}

	async function executeAction() {
		if (!sessionId) { alert('No session. Click New Episode.'); return; }
		const tool = document.getElementById('tool-select').value;
		const params = collectParams(tool);
		const execBtn = document.getElementById('exec-btn');
		execBtn.disabled = true;
		execBtn.textContent = 'Running...';
		const resp = await fetch(BASE_URL + '/step', {
			method: 'POST', headers: {'Content-Type': 'application/json'},
			body: JSON.stringify({session_id: sessionId, action: {tool, params}})
		});
		const data = await resp.json();
		execBtn.disabled = false;
		execBtn.textContent = 'Execute';
		if (data.error) { addLog(tool, 'ERROR: ' + data.error, 0); return; }
		totalReward += (data.reward || 0);
		document.getElementById('reward-display').textContent = totalReward.toFixed(2);
		const obs = data.observation;
		if (obs.last_action_result && obs.last_action_result.includes('overlaps with protected')) {
			violations++;
			document.getElementById('violations-display').textContent = String(violations);
		}
		addLog(tool, obs.last_action_result || '', Number(data.reward || 0));
		renderObservation(obs, {});
		if (data.done) {
			await showScoreModal(obs, Number(data.reward || 0), totalReward);
		}
		if (tool === 'Bookings.search') {
			updateParamFields();
		}
	}

	function collectParams(tool) {
		const get = id => { const el = document.getElementById(id); return el ? el.value : ''; };
		switch (tool) {
			case 'Email.list_recent': {
				const unreadEl = document.getElementById('p-unread');
				const role = get('p-from-role');
				const filters = { unread: unreadEl ? unreadEl.checked : true };
				if (role) filters.from_role = role;
				return {time_window: 'today', filters};
			}
			case 'Email.get': return {thread_id: get('p-thread-id')};
			case 'Email.add_label': return {thread_id: get('p-label-tid'), label: get('p-label')};
			case 'Email.send_reply': return {thread_id: get('p-reply-tid'), text: get('p-reply-text')};
			case 'Cal.list': return {day: get('p-cal-day') || 'today'};
			case 'Cal.create_event': return {start: get('p-ev-start'), end: get('p-ev-end'), title: get('p-ev-title'), tags: get('p-ev-tags').split(',').map(s=>s.trim()).filter(Boolean)};
			case 'Cal.move_event': return {event_id: get('p-move-eid'), new_start: get('p-move-start'), new_end: get('p-move-end')};
			case 'Tasks.list': return {filter: get('p-task-filter')};
			case 'Tasks.create': return {title: get('p-task-title'), due: get('p-task-due'), priority: get('p-task-priority'), origin_thread_id: get('p-task-tid') || null};
			case 'Tasks.update': {
				const fields = {status: get('p-upd-status')};
				const due = get('p-upd-due');
				const priority = get('p-upd-priority');
				if (due) fields.due = due;
				if (priority) fields.priority = priority;
				return {task_id: get('p-upd-tid'), fields};
			}
			case 'Bookings.search': return {kind: get('p-bk-kind'), time_window: get('p-bk-window')};
			case 'Bookings.book': return {option_id: get('p-bk-option')};
			default: return {};
		}
	}

	function updateParamFields() {
		const toolSelect = document.getElementById('tool-select');
		const el = document.getElementById('param-fields');
		if (!toolSelect || !el) {
			return;
		}
		const tool = toolSelect.value;
		const bookingOpts = lastBookingOptions.map(o=>`<option value="${o.option_id}">${o.description}</option>`).join('');
		const fields = {
			'Email.list_recent': `<div class="form-row"><label class="form-label"><input type="checkbox" id="p-unread" checked> Unread only</label></div><div class="form-row"><label class="form-label">From role</label><select id="p-from-role"><option value="">any</option><option value="boss">boss</option><option value="family">family</option><option value="colleague">colleague</option></select></div>`,
			'Email.get': `<div class="form-row"><label class="form-label">Thread ID</label><input type="text" id="p-thread-id" placeholder="e.g. abc12345"></div>`,
			'Email.add_label': `<div class="form-row"><label class="form-label">Thread ID</label><input type="text" id="p-label-tid"></div><div class="form-row"><label class="form-label">Label</label><select id="p-label"><option>CRITICAL</option><option>WORK</option><option>SOCIAL</option><option>FYI</option><option>LATER</option></select></div>`,
			'Email.send_reply': `<div class="form-row"><label class="form-label">Thread ID</label><input type="text" id="p-reply-tid"></div><div class="form-row"><label class="form-label">Reply Text</label><textarea id="p-reply-text" placeholder="e.g. Confirmed for 3pm today"></textarea></div>`,
			'Cal.list': `<div class="form-row"><label class="form-label">Day</label><input type="text" id="p-cal-day" value="today" placeholder="today or YYYY-MM-DD"></div>`,
			'Cal.create_event': `<div class="form-row"><label class="form-label">Title</label><input type="text" id="p-ev-title" placeholder="e.g. Deep Work Block"></div><div class="form-row"><label class="form-label">Start</label><input type="text" id="p-ev-start" placeholder="HH:MM e.g. 10:00"></div><div class="form-row"><label class="form-label">End</label><input type="text" id="p-ev-end" placeholder="HH:MM e.g. 11:30"></div><div class="form-row"><label class="form-label">Tags (comma-separated)</label><input type="text" id="p-ev-tags" placeholder="focus,work"></div>`,
			'Cal.move_event': `<div class="form-row"><label class="form-label">Event ID</label><input type="text" id="p-move-eid"></div><div class="form-row"><label class="form-label">New Start</label><input type="text" id="p-move-start" placeholder="HH:MM"></div><div class="form-row"><label class="form-label">New End</label><input type="text" id="p-move-end" placeholder="HH:MM"></div>`,
			'Tasks.list': `<div class="form-row"><label class="form-label">Filter</label><select id="p-task-filter"><option>all</option><option>open</option><option>critical</option></select></div>`,
			'Tasks.create': `<div class="form-row"><label class="form-label">Title</label><input type="text" id="p-task-title"></div><div class="form-row"><label class="form-label">Due</label><input type="text" id="p-task-due" placeholder="today|tomorrow|YYYY-MM-DD"></div><div class="form-row"><label class="form-label">Priority</label><select id="p-task-priority"><option>low</option><option>med</option><option>high</option><option>critical</option></select></div><div class="form-row"><label class="form-label">Origin Thread ID (optional)</label><input type="text" id="p-task-tid"></div>`,
			'Tasks.update': `<div class="form-row"><label class="form-label">Task ID</label><input type="text" id="p-upd-tid"></div><div class="form-row"><label class="form-label">Status</label><select id="p-upd-status"><option>open</option><option>in_progress</option><option>done</option></select></div><div class="form-row"><label class="form-label">Due (optional)</label><input type="text" id="p-upd-due" placeholder="today|tomorrow|YYYY-MM-DD"></div><div class="form-row"><label class="form-label">Priority (optional)</label><select id="p-upd-priority"><option value="">(no change)</option><option>low</option><option>med</option><option>high</option><option>critical</option></select></div>`,
			'Bookings.search': `<div class="form-row"><label class="form-label">Kind</label><select id="p-bk-kind"><option>call_link</option><option>room</option><option>ride</option></select></div><div class="form-row"><label class="form-label">Time Window (HH:MM-HH:MM)</label><input type="text" id="p-bk-window" placeholder="10:00-12:00"></div>`,
			'Bookings.book': `<div class="form-row"><label class="form-label">Option ID</label><select id="p-bk-option">${bookingOpts}</select></div>`,
			'Env.commit_plan': `<div class="form-row" style="color:var(--warning);font-size:12px">This will finalize your plan and end the episode.</div>`,
			'Env.get_tool_catalog': `<div class="form-row" style="color:var(--text-muted);font-size:11px">Retrieves available tools and their status</div>`
		};
		el.innerHTML = fields[tool] || '';
	}

	function addLog(tool, result, reward) {
		const log = document.getElementById('action-log');
		const entry = document.createElement('div');
		entry.className = 'log-entry';
		const rewardClass = reward >= 0 ? 'log-reward' : 'log-reward neg';
		entry.innerHTML = `<span class="log-action">${tool}</span> <span class="${rewardClass}">${reward>=0?'+':''}${reward.toFixed(2)}</span><br><span class="log-result">${result}</span>`;
		log.insertBefore(entry, log.firstChild);
	}

	function quickGet(threadId) {
		document.getElementById('tool-select').value = 'Email.get';
		updateParamFields();
		setTimeout(() => {
			const el = document.getElementById('p-thread-id');
			if (el) { el.value = threadId; }
		}, 30);
	}

	async function showScoreModal(obs, lastReward, total) {
		const modal = document.getElementById('score-modal');
		const breakdown = document.getElementById('score-breakdown');
		let grade = null;
		try {
			const resp = await fetch(BASE_URL + '/grade?session_id=' + encodeURIComponent(sessionId));
			grade = await resp.json();
		} catch (e) {
			grade = null;
		}
		const details = grade && grade.details ? grade.details : {};
		const summary = grade && grade.summary ? grade.summary : {};
		const feas = details.feasibility != null ? Number(details.feasibility).toFixed(2) : '-';
		const crit = details.criticality != null ? Number(details.criticality).toFixed(2) : '-';
		const viol = details.violations != null ? String(details.violations) : '-';
		const eff = details.efficiency != null ? Number(details.efficiency).toFixed(2) : '-';
		const term = details.terminal_reward != null ? Number(details.terminal_reward).toFixed(3) : Number(lastReward).toFixed(3);
		const score = summary.score != null ? Number(summary.score).toFixed(3) : '-';
		const passed = summary.pass === true ? 'yes' : (summary.pass === false ? 'no' : '-');
		breakdown.innerHTML = `
			<div class="score-row"><span class="score-label">Task Score</span><span class="score-val">${score}</span></div>
			<div class="score-row"><span class="score-label">Pass</span><span class="score-val">${passed}</span></div>
			<div class="score-row"><span class="score-label">Feasibility</span><span class="score-val">${feas}</span></div>
			<div class="score-row"><span class="score-label">Criticality</span><span class="score-val">${crit}</span></div>
			<div class="score-row"><span class="score-label">Violations</span><span class="score-val">${viol}</span></div>
			<div class="score-row"><span class="score-label">Efficiency</span><span class="score-val">${eff}</span></div>
			<div class="score-row"><span class="score-label">Terminal Reward</span><span class="score-val" style="color:var(--accent-light)">${term}</span></div>
			<div class="score-row"><span class="score-label">Cumulative Reward</span><span class="score-val" style="color:var(--success)">${Number(total).toFixed(3)}</span></div>
		`;
		modal.classList.add('visible');
	}
</script>
</body>
</html>"""
		return HTMLResponse(html_content)
