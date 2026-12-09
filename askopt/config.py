"""Paths and defaults."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
CACHE_DIR = DATA_DIR / "llm_cache"

# Model names change over time: override with --model or these environment variables.
DEFAULT_MODELS = {
    "anthropic": os.environ.get("ASKOPT_ANTHROPIC_MODEL", ""),     # set with --model or this variable
    "openai": os.environ.get("ASKOPT_OPENAI_MODEL", "gpt-4o-mini"),
}

REL_TOL = 1e-4          # an answer is correct if its optimal value is within 0.01% of the reference
ABS_TOL = 1e-6
SOLVE_TIME_LIMIT = 30   # seconds per model
MAX_REPAIRS = 2         # self-correction rounds after a failed attempt
FEW_SHOT_K = 3
