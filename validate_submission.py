#!/usr/bin/env python3
"""
validate_submission.py
Windows-compatible replacement for validate-submission.sh
Tests: (1) HF Space is live, (2) Docker builds, (3) basic API works.

Usage:
    python validate_submission.py https://your-username-daily-plan-env.hf.space
    python validate_submission.py https://your-username-daily-plan-env.hf.space .
"""
from __future__ import annotations
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PASS_COUNT = 0
FAIL_COUNT = 0


def ok(msg: str) -> None:
    global PASS_COUNT
    print(f"  ✅ PASSED -- {msg}")
    PASS_COUNT += 1


def fail(msg: str, hint: str = "") -> None:
    global FAIL_COUNT
    print(f"  ❌ FAILED -- {msg}")
    if hint:
        print(f"     Hint: {hint}")
    FAIL_COUNT += 1


def stop(step: str) -> None:
    print(f"\nValidation stopped at {step}. Fix the above before continuing.\n")
    sys.exit(1)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python validate_submission.py <hf_space_url> [repo_dir]")
        print("Example: python validate_submission.py https://my-user-daily-plan-env.hf.space .")
        sys.exit(1)

    ping_url = sys.argv[1].rstrip("/")
    repo_dir = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else Path(".").resolve()

    print("\n" + "=" * 50)
    print("  OpenEnv Submission Validator (Python)")
    print("=" * 50)
    print(f"  Repo:     {repo_dir}")
    print(f"  Ping URL: {ping_url}")
    print()

    # -- STEP 1: Ping HF Space --
    print("Step 1/3: Pinging HF Space ...")
    try:
        import urllib.request
        import urllib.error

        req = urllib.request.Request(
            f"{ping_url}/reset",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            if resp.status == 200:
                ok("HF Space is live and responds to /reset")
            else:
                fail(
                    f"HF Space /reset returned HTTP {resp.status} (expected 200)",
                    f"Make sure your Space is Running at {ping_url}",
                )
                stop("Step 1")
    except urllib.error.URLError as e:
        fail(
            f"HF Space not reachable: {e}",
            f"Check the Space is Running at: {ping_url}",
        )
        stop("Step 1")
    except Exception as e:
        fail(f"Unexpected error pinging HF Space: {e}")
        stop("Step 1")

    # -- STEP 2: Docker build --
    print("\nStep 2/3: Running docker build ...")
    import shutil

    if not shutil.which("docker"):
        fail(
            "docker command not found",
            "Install Docker Desktop: https://www.docker.com/products/docker-desktop/",
        )
        stop("Step 2")

    dockerfile_path = None
    for candidate in [
        repo_dir / "daily_plan_env" / "server" / "Dockerfile",
        repo_dir / "server" / "Dockerfile",
        repo_dir / "Dockerfile",
    ]:
        if candidate.is_file():
            dockerfile_path = candidate
            break

    if not dockerfile_path:
        fail("No Dockerfile found")
        stop("Step 2")

    print(f"  Found Dockerfile: {dockerfile_path}")
    # Docker build context = directory containing daily_plan_env/
    build_context = repo_dir / "daily_plan_env"
    result = subprocess.run(
        [
            "docker",
            "build",
            "-t",
            "daily-plan-env-validate:latest",
            "-f",
            str(dockerfile_path),
            str(build_context),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode == 0:
        ok("Docker build succeeded")
    else:
        fail("Docker build failed", result.stderr[-500:] if result.stderr else "No stderr")
        stop("Step 2")

    # -- STEP 3: Basic API validation --
    print("\nStep 3/3: Running basic API validation ...")
    # Run verify_setup.py which does not need openenv CLI
    verify_path = repo_dir / "verify_setup.py"
    if verify_path.is_file():
        result = subprocess.run(
            [sys.executable, str(verify_path)],
            capture_output=True,
            text=True,
            cwd=str(repo_dir),
        )
        if result.returncode == 0:
            ok("verify_setup.py passed all checks")
        else:
            fail("verify_setup.py found issues", result.stdout[-300:])
            stop("Step 3")
    else:
        fail("verify_setup.py not found", "Run the Fix Prompt to create verify_setup.py")
        stop("Step 3")

    # -- SUMMARY --
    print()
    print("=" * 50)
    if FAIL_COUNT == 0:
        print("  🎉 All 3/3 checks passed!")
        print("  Your submission is ready.")
        print("  Submit these URLs:")
        print("    GitHub:       https://github.com/YOUR_USERNAME/daily-plan-env")
        print(f"    HF Space:     {ping_url}")
    else:
        print(f"  {FAIL_COUNT} check(s) failed. Fix before submitting.")
    print("=" * 50)


if __name__ == "__main__":
    main()
