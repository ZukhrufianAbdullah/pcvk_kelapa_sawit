"""Evaluation data loader for PalmSense."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_EVAL_PATH = BASE_DIR / "models" / "evaluation_metrics.json"


@lru_cache(maxsize=1)
def load_evaluation_metrics(eval_path: str | Path = DEFAULT_EVAL_PATH) -> dict[str, Any] | None:
    """Load precomputed test evaluation metrics exported from the notebook pipeline."""
    resolved = Path(eval_path)
    if not resolved.exists():
        return None

    with open(resolved, "r", encoding="utf-8") as fh:
        return json.load(fh)
