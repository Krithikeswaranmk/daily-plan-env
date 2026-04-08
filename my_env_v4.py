"""
Compatibility shim - re-exports DailyPlanEnv under my_env_v4 naming convention.
"""
from __future__ import annotations
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from daily_plan_env.client import DailyPlanEnv, SyncDailyPlanEnv
from daily_plan_env.models import DailyPlanAction, DailyPlanObservation, DailyPlanState

# Aliases for evaluation pipeline compatibility
MyEnvV4Env = DailyPlanEnv
MyEnvV4Action = DailyPlanAction
MyEnvV4Observation = DailyPlanObservation
MyEnvV4State = DailyPlanState

__all__ = [
    "MyEnvV4Env",
    "MyEnvV4Action",
    "MyEnvV4Observation",
    "MyEnvV4State",
    "DailyPlanEnv",
    "DailyPlanAction",
    "DailyPlanObservation",
    "DailyPlanState",
]
