#!/usr/bin/env python3
"""
verify_setup.py - Pre-submission verification.
Works on Python 3.10, 3.11, 3.12, 3.13 on Windows/Linux/Mac.
Does NOT require openenv-core.

Run: python verify_setup.py
"""
from __future__ import annotations
import sys
import os
import importlib.util

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

PASS_COUNT = 0
FAIL_COUNT = 0
WARN_COUNT = 0


def ok(label: str) -> None:
    global PASS_COUNT
    print(f"  ✅  {label}")
    PASS_COUNT += 1


def fail(label: str, hint: str = "") -> None:
    global FAIL_COUNT
    print(f"  ❌  {label}")
    if hint:
        print(f"       → {hint}")
    FAIL_COUNT += 1


def warn(label: str, hint: str = "") -> None:
    global WARN_COUNT
    print(f"  ⚠️  {label}")
    if hint:
        print(f"       → {hint}")
    WARN_COUNT += 1


def section(title: str) -> None:
    print(f"\n{'=' * 55}")
    print(f"  {title}")
    print(f"{'=' * 55}")


# -- PYTHON VERSION --
section("Python Version")
major, minor = sys.version_info[:2]
if (major, minor) >= (3, 10):
    ok(f"Python {major}.{minor} (>= 3.10 required)")
else:
    fail(
        f"Python {major}.{minor} - need 3.10+",
        "Install Python 3.11 from python.org and retry",
    )

# -- FILE EXISTENCE --
section("File Structure")
required_files = [
    "inference.py",
    "my_env_v4.py",
    "verify_setup.py",
    "README.md",
    "daily_plan_env/__init__.py",
    "daily_plan_env/models.py",
    "daily_plan_env/client.py",
    "daily_plan_env/openenv.yaml",
    "daily_plan_env/pyproject.toml",
    "daily_plan_env/README.md",
    "daily_plan_env/server/__init__.py",
    "daily_plan_env/server/app.py",
    "daily_plan_env/server/daily_plan_environment.py",
    "daily_plan_env/server/requirements.txt",
    "daily_plan_env/server/Dockerfile",
    "daily_plan_env/server/test_daily_plan_environment.py",
    "daily_plan_env/server/test_tasks.py",
]
for f in required_files:
    path = os.path.join(ROOT, f.replace("/", os.sep))
    if os.path.isfile(path):
        ok(f"exists: {f}")
    else:
        fail(f"MISSING: {f}", "Create this file - see Prompt 1/2/3 for content")

# -- NO BAD IMPORTS --
section("Dependency Check (no openenv-core required)")
bad_import_files = [
    "daily_plan_env/models.py",
    "daily_plan_env/client.py",
    "daily_plan_env/server/app.py",
    "daily_plan_env/server/daily_plan_environment.py",
]
for rel_path in bad_import_files:
    abs_path = os.path.join(ROOT, rel_path.replace("/", os.sep))
    if not os.path.isfile(abs_path):
        continue
    with open(abs_path, encoding="utf-8") as f:
        content = f.read()
    if "from openenv.core import" in content or "from openenv import" in content:
        fail(
            f"{rel_path} has openenv.core import",
            "Remove all 'from openenv.core import' lines - see Fix Prompt Step 4-7",
        )
    else:
        ok(f"{rel_path} - no problematic openenv imports")

# -- PYDANTIC V2 CHECK --
section("Pydantic v2 Compatibility")
check_files = [
    "daily_plan_env/models.py",
    "daily_plan_env/server/daily_plan_environment.py",
    "daily_plan_env/server/app.py",
    "daily_plan_env/client.py",
    "inference.py",
]
for rel_path in check_files:
    abs_path = os.path.join(ROOT, rel_path.replace("/", os.sep))
    if not os.path.isfile(abs_path):
        continue
    with open(abs_path, encoding="utf-8") as f:
        content = f.read()
    import re

    # Look for .dict() not preceded by model_dump (simple heuristic)
    bad_patterns = re.findall(r"(?<!model_dump)\b\.dict\(\)", content)
    if bad_patterns:
        fail(
            f"{rel_path} uses .dict() - must use .model_dump()",
            "Replace all .dict() with .model_dump()",
        )
    else:
        ok(f"{rel_path} - uses .model_dump() correctly")

# -- PYTHON IMPORTS --
section("Python Import Tests")

try:
    from daily_plan_env.models import DailyPlanAction, DailyPlanObservation, DailyPlanState

    ok("daily_plan_env.models imports successfully")
except Exception as e:
    fail("daily_plan_env.models FAILED to import", str(e))

try:
    from daily_plan_env.server.daily_plan_environment import DailyPlanEnvironment

    ok("daily_plan_environment.py imports successfully")
except Exception as e:
    fail("daily_plan_environment.py FAILED to import", str(e))

try:
    from daily_plan_env.client import DailyPlanEnv

    ok("client.py imports successfully")
except Exception as e:
    fail("client.py FAILED to import", str(e))

try:
    from my_env_v4 import MyEnvV4Env, MyEnvV4Action

    ok("my_env_v4.py imports successfully")
except Exception as e:
    fail("my_env_v4.py FAILED to import", str(e))

# -- ENVIRONMENT FUNCTIONALITY --
section("Environment Functionality")
try:
    from daily_plan_env.server.daily_plan_environment import DailyPlanEnvironment
    from daily_plan_env.models import DailyPlanAction

    env = DailyPlanEnvironment()
    obs, info = env.reset()
    ok("env.reset() executes without error")

    assert obs is not None, "obs is None"
    ok("reset() returns observation object")

    assert "phase" in info, f"'phase' not in info: {info}"
    ok(f"reset() info has 'phase' key (got: {info.get('phase')})")

    assert "task" in info, f"'task' not in info: {info}"
    ok(f"reset() info has 'task' key (got: {info.get('task')})")

    obs_task, info_task = env.reset(task="basic_day_planning")
    assert info_task.get("task") == "basic_day_planning"
    assert getattr(obs_task, "task_name", None) == "basic_day_planning"
    ok("env.reset(task=...) works and task is visible in observation")

    assert hasattr(obs, "emails"), "obs missing 'emails'"
    assert len(obs.emails) >= 1, f"Too few emails: {len(obs.emails)}"
    ok(f"Observation has {len(obs.emails)} emails")

    assert hasattr(obs, "tasks"), "obs missing 'tasks'"
    assert len(obs.tasks) >= 1, f"Too few tasks: {len(obs.tasks)}"
    ok(f"Observation has {len(obs.tasks)} tasks")

    assert hasattr(obs, "calendar_events"), "obs missing 'calendar_events'"
    ok(f"Observation has {len(obs.calendar_events)} calendar events")

    # Test a tool step
    obs2, reward, done, info2 = env.step(DailyPlanAction(tool="Cal.list", params={"day": "today"}))
    assert isinstance(reward, float), f"reward is not float: {type(reward)}"
    assert isinstance(done, bool), f"done is not bool: {type(done)}"
    assert done is False, "Cal.list should not end episode"
    ok(f"env.step(Cal.list) works - reward={reward:.3f}, done={done}")

    # Test commit
    obs3, r3, done3, _ = env.step(DailyPlanAction(tool="Env.commit_plan", params={}))
    assert done3 is True, "commit_plan should set done=True"
    assert -1.5 <= r3 <= 1.5, f"terminal reward out of range: {r3}"
    ok(f"env.step(commit_plan) ends episode - terminal_reward={r3:.3f}")

    grade = env.grade_episode()
    assert "summary" in grade and "details" in grade
    ok("env.grade_episode() returns summary/details schema")

    # Test observation serialization (critical for Pydantic v2)
    obs_dict = obs3.model_dump()
    assert isinstance(obs_dict, dict), "model_dump() must return dict"
    ok("obs.model_dump() works (Pydantic v2 compatible)")

except AssertionError as ae:
    fail(f"Assertion failed: {ae}")
except Exception as e:
    fail(f"Environment functionality error: {type(e).__name__}: {e}")
    import traceback

    traceback.print_exc()

# -- OPENENV.YAML --
section("OpenEnv Configuration")
yaml_path = os.path.join(ROOT, "daily_plan_env", "openenv.yaml")
if os.path.isfile(yaml_path):
    try:
        import yaml

        with open(yaml_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        for key in ("name", "version", "description"):
            if key in cfg:
                ok(f"openenv.yaml has '{key}': {cfg[key]}")
            else:
                fail(f"openenv.yaml missing '{key}'")
    except ImportError:
        warn("PyYAML not installed - skipping YAML validation", "Not critical; run: pip install pyyaml")
    except Exception as e:
        fail(f"openenv.yaml parse error: {e}")
else:
    fail("openenv.yaml not found")

# -- DOCKERFILE --
section("Dockerfile")
dockerfile_path = os.path.join(ROOT, "daily_plan_env", "server", "Dockerfile")
if os.path.isfile(dockerfile_path):
    with open(dockerfile_path, encoding="utf-8") as f:
        df = f.read()
    if "FROM python:3.11-slim" in df or "FROM python:3.12-slim" in df:
        ok("Dockerfile uses python:3.11-slim or 3.12-slim base")
    elif "FROM" in df:
        warn("Dockerfile base image might not be available", "Change to: FROM python:3.11-slim")
    else:
        fail("Dockerfile has no FROM instruction")

    for check_line, hint in [
        ("EXPOSE 8000", "Add: EXPOSE 8000"),
        ("uvicorn", "CMD must use uvicorn to start server"),
        ("HEALTHCHECK", "Add HEALTHCHECK for Docker deployments"),
    ]:
        if check_line in df:
            ok(f"Dockerfile has: {check_line}")
        else:
            fail(f"Dockerfile missing: {check_line}", hint)
else:
    fail("Dockerfile not found")

# -- INFERENCE SCRIPT --
section("Inference Script")
inf_path = os.path.join(ROOT, "inference.py")
if os.path.isfile(inf_path):
    with open(inf_path, encoding="utf-8") as f:
        inf = f.read()
    for check_line, hint in [
        ("[START]", "Add log_start() that prints [START] line"),
        ("[STEP]", "Add log_step() that prints [STEP] line"),
        ("[END]", "Add log_end() that prints [END] line"),
        ("from openai import OpenAI", "Must use OpenAI client"),
        ("API_BASE_URL", "Must read API_BASE_URL from env"),
        ("MODEL_NAME", "Must read MODEL_NAME from env"),
        ("HF_TOKEN", "Must read HF_TOKEN from env"),
        ("asyncio.run(main())", "Must have asyncio.run(main()) entry point"),
    ]:
        if check_line in inf:
            ok(f"inference.py: {check_line}")
        else:
            fail(f"inference.py missing: {check_line}", hint)
    if ".dict()" in inf and ".model_dump()" not in inf:
        fail("inference.py uses .dict() - replace with .model_dump()")
    else:
        ok("inference.py: no .dict() issues")
else:
    fail("inference.py not found at project root")

# -- TASK/GRADE ENDPOINTS --
section("Task and Grade API Wiring")
app_path = os.path.join(ROOT, "daily_plan_env", "server", "app.py")
if os.path.isfile(app_path):
    with open(app_path, encoding="utf-8") as f:
        app_content = f.read()
    for needle in ["@app.get(\"/tasks\")", "@app.get(\"/grade\")", "env.reset(task=task_name)"]:
        if needle in app_content:
            ok(f"app.py contains: {needle}")
        else:
            fail(f"app.py missing: {needle}")
else:
    fail("app.py not found")

# -- DOCKER AVAILABILITY --
section("Docker (optional)")
import shutil

if shutil.which("docker"):
    ok("docker command found on PATH")
    try:
        import subprocess

        r = subprocess.run(["docker", "info"], capture_output=True, timeout=5)
        if r.returncode == 0:
            ok("Docker daemon is running")
        else:
            warn("Docker found but daemon not running", "Start Docker Desktop before building/deploying")
    except Exception:
        warn("Could not check Docker daemon status")
else:
    warn(
        "docker not found on PATH",
        "Install Docker Desktop from https://www.docker.com/products/docker-desktop/",
    )

# -- SUMMARY --
print(f"\n{'=' * 55}")
total = PASS_COUNT + FAIL_COUNT + WARN_COUNT
print(f"  RESULTS: {PASS_COUNT} passed  |  {FAIL_COUNT} failed  |  {WARN_COUNT} warnings")
print(f"{'=' * 55}")

if FAIL_COUNT == 0:
    print("  🎉 All critical checks passed! Ready for next step.")
    print("  Start server: uvicorn daily_plan_env.server.app:app --port 8000")
else:
    print(f"  Fix the {FAIL_COUNT} failing check(s) above before proceeding.")
    print("  Re-run: python verify_setup.py")

sys.exit(0 if FAIL_COUNT == 0 else 1)
