"""
Phase 3 shared paths.

Phase 3 reuses Phase 2's common.py (imported, never copied). Every Phase 3
script starts with `from p3 import C, p3` and writes only inside Phase 3/.
"""
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PHASE3_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
PROJECT_ROOT = os.path.abspath(os.path.join(PHASE3_ROOT, ".."))
PHASE2_SCRIPTS = os.path.join(PROJECT_ROOT, "Phase 2", "scripts")
if PHASE2_SCRIPTS not in sys.path:
    sys.path.insert(0, PHASE2_SCRIPTS)

import common as C  # noqa: E402  (Phase 2 shared module)


def p3(*parts):
    """Path inside Phase 3/."""
    return os.path.join(PHASE3_ROOT, *parts)


METRICS_DIR = p3("outputs", "metrics")
MAP_DIR = p3("outputs", "maps")
MODEL_DIR = p3("outputs", "models")
RAW_DIR = p3("data", "raw")
PROC_DIR = p3("data", "processed")
for _d in (METRICS_DIR, MAP_DIR, MODEL_DIR, RAW_DIR, PROC_DIR):
    os.makedirs(_d, exist_ok=True)
