"""Model loader for PalmSense (loads the exported scikit-learn KNN pipeline once)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "model_sawit_knn.joblib"


@lru_cache(maxsize=1)
def load_model_bundle(model_path: str | Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Load and cache the exported model bundle from disk."""
    resolved = Path(model_path)
    if not resolved.exists():
        raise FileNotFoundError(
            f"File model tidak ditemukan di '{resolved}'. "
            "Jalankan 'python export_model.py' terlebih dahulu."
        )

    bundle = joblib.load(resolved)
    if not isinstance(bundle, dict) or "model" not in bundle or "fitur" not in bundle:
        raise ValueError("Format file model tidak valid (harus memuat 'model' dan 'fitur').")

    return bundle
