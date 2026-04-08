from __future__ import annotations

import os

from fastapi import FastAPI, WebSocket
from fastapi.responses import HTMLResponse, JSONResponse

from daily_plan_env.models import DailyPlanAction
from daily_plan_env.server.daily_plan_environment import DailyPlanEnvironment
from daily_plan_env.tasks import TASKS

app = FastAPI(title="Daily Plan Synthesis Environment", version="1.0.0")
env = DailyPlanEnvironment()
ENABLE_WEB_INTERFACE = os.getenv("ENABLE_WEB_INTERFACE", "true").lower() in {
    "1",
    "true",
    "yes",
}


@app.get("/health")
async def health():
    return {"status": "ok", "env": "daily-plan-env"}


@app.post("/reset")
async def http_reset(body: dict | None = None):
    payload = body or {}
    task_name = payload.get("task")
    obs, info = await env.reset(task=task_name)
    return {"observation": obs.model_dump(), "info": info}


@app.post("/step")
async def http_step(action: DailyPlanAction):
    obs, reward, done, info = await env.step(action)
    return {
        "observation": obs.model_dump(),
        "reward": reward,
        "done": done,
        "info": info,
    }


@app.get("/state")
async def http_state():
    state = await env.state()
    return state.model_dump()


@app.websocket("/reset")
async def ws_reset(websocket: WebSocket):
    await websocket.accept()
    try:
        obs, info = await env.reset()
        await websocket.send_json({"observation": obs.model_dump(), "info": info})
    except Exception as e:
        await websocket.send_json({"error": str(e)})
    finally:
        await websocket.close()


@app.websocket("/step")
async def ws_step(websocket: WebSocket):
    await websocket.accept()
    try:
        data = await websocket.receive_json()
        action = DailyPlanAction(**data)
        obs, reward, done, info = await env.step(action)
        await websocket.send_json(
            {
                "observation": obs.model_dump(),
                "reward": reward,
                "done": done,
                "info": info,
            }
        )
    except Exception as e:
        await websocket.send_json({"error": str(e)})
    finally:
        await websocket.close()


@app.websocket("/state")
async def ws_state(websocket: WebSocket):
    await websocket.accept()
    try:
        state = await env.state()
        await websocket.send_json(state.model_dump())
    except Exception as e:
        await websocket.send_json({"error": str(e)})
    finally:
        await websocket.close()


@app.get("/tasks")
async def list_tasks():
    return [
        {"name": t.name, "description": t.description, "difficulty": t.difficulty}
        for t in TASKS
    ]


@app.post("/grade/{task_name}")
async def grade_task(task_name: str):
    task = next((t for t in TASKS if t.name == task_name), None)
    if not task:
        return JSONResponse({"error": f"Unknown task: {task_name}"}, status_code=404)
    try:
        state = await env.state()
        score = task.grader(state)
        return {"task": task_name, "score": score, "difficulty": task.difficulty}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/grade")
async def grade_summary():
    try:
        state = await env.state()
        summary_score = min(1.0, max(0.0, float(state.score + 2.0) / 7.0))
        return {
            "summary": {"score": summary_score, "pass": summary_score >= 0.5},
            "details": {
                "tasks_completed": state.tasks_completed,
                "emails_triaged": state.emails_triaged,
                "bookings_made": state.bookings_made,
                "step_count": state.step_count,
            },
        }
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/web", response_class=HTMLResponse)
async def web_ui():
    if not ENABLE_WEB_INTERFACE:
        return HTMLResponse(content="<h3>Web interface disabled</h3>", status_code=503)
    return HTMLResponse(content=WEB_UI_HTML)


WEB_UI_HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Daily Plan Synthesis - OpenEnv</title>
    <style>
        body { font-family: monospace; background: #0d1117; color: #c9d1d9; padding: 20px; }
        h1 { color: #58a6ff; }
        .panel { display: flex; gap: 20px; }
        .left, .right { flex: 1; background: #161b22; padding: 15px; border-radius: 8px; }
        button { background: #238636; color: white; border: none; padding: 8px 16px; cursor: pointer; border-radius: 4px; margin: 4px; }
        button:hover { background: #2ea043; }
        textarea { width: 100%; height: 120px; background: #0d1117; color: #c9d1d9; border: 1px solid #30363d; border-radius: 4px; font-family: monospace; padding: 8px; }
        pre { background: #0d1117; padding: 10px; border-radius: 4px; overflow-x: auto; white-space: pre-wrap; max-height: 400px; overflow-y: auto; }
        label { color: #8b949e; font-size: 12px; }
    </style>
</head>
<body>
    <h1>Daily Plan Synthesis Environment</h1>
    <p>OpenEnv Hackathon - Meta x Hugging Face x Scaler</p>
    <div class="panel">
        <div class="left">
            <h3>Agent Controls</h3>
            <button onclick="doReset()">Reset Episode</button>
            <button onclick="doState()">Get State</button>
            <br><br>
            <label>Action JSON:</label><br>
            <textarea id="actionInput">{"tool": "Email.list_recent", "params": {"time_window": "today", "filters": {"unread": true}}}</textarea>
            <br>
            <button onclick="doStep()">Step</button>
            <button onclick="commitPlan()">Commit Plan</button>
            <br><br>
            <h4>Quick Actions:</h4>
            <button onclick="setAction('Email.list_recent', {time_window:'today'})">List Emails</button>
            <button onclick="setAction('Cal.list', {day:'today'})">List Calendar</button>
            <button onclick="setAction('Tasks.list', {filter:'critical'})">Critical Tasks</button>
            <button onclick="setAction('Bookings.search', {kind:'room', time_window:'10:00-12:00'})">Search Rooms</button>
            <button onclick="setAction('Env.get_tool_catalog', {})">Tool Catalog</button>
        </div>
        <div class="right">
            <h3>Observation / State</h3>
            <pre id="output">Click "Reset Episode" to start a new episode...</pre>
        </div>
    </div>
    <br>
    <h3>Action Log</h3>
    <pre id="log" style="max-height:300px; overflow-y:auto;"></pre>
    <script>
        const base = window.location.origin;
        let stepCount = 0;
        function log(msg) {
            const el = document.getElementById('log');
            el.textContent = msg + "\\n" + el.textContent;
        }
        function setAction(tool, params) {
            document.getElementById('actionInput').value = JSON.stringify({tool, params}, null, 2);
        }
        function commitPlan() {
            setAction('Env.commit_plan', {});
            doStep();
        }
        async function doReset() {
            stepCount = 0;
            const r = await fetch(base + '/reset', {method: 'POST'});
            const data = await r.json();
            document.getElementById('output').textContent = JSON.stringify(data, null, 2);
            log('[RESET] New episode started');
        }
        async function doStep() {
            try {
                const raw = document.getElementById('actionInput').value;
                const action = JSON.parse(raw);
                stepCount++;
                const r = await fetch(base + '/step', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(action)
                });
                const data = await r.json();
                document.getElementById('output').textContent = JSON.stringify(data, null, 2);
                log('[STEP ' + stepCount + '] ' + action.tool + ' -> reward=' + (data.reward || 0).toFixed(3) + ' done=' + data.done);
            } catch(e) {
                log('[ERROR] ' + e.message);
            }
        }
        async function doState() {
            const r = await fetch(base + '/state');
            const data = await r.json();
            document.getElementById('output').textContent = JSON.stringify(data, null, 2);
            log('[STATE] step=' + (data.step_count || 0) + ' score=' + (data.score || 0).toFixed(3));
        }
    </script>
</body>
</html>
"""
