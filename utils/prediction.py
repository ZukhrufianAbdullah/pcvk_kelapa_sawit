"""Prediction helper combining notebook-consistent preprocessing and KNN inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from utils.model_loader import load_model_bundle
from utils.preprocessing import CLASS_ORDER, extract_features_from_path

CATEGORY_META: dict[str, dict[str, str]] = {
    "Mentah": {
        "display_label": "MENTAH",
        "color_key": "mentah",
        "badge_color": "#2E7D32",
        "description": (
            "Buah kelapa sawit teridentifikasi berada pada fase mentah (unripe) "
            "berdasarkan dominasi karakteristik warna RGB-HSV."
        ),
    },
    "Setengah Matang": {
        "display_label": "SETENGAH MATANG",
        "color_key": "setengah-matang",
        "badge_color": "#F4C542",
        "description": (
            "Buah kelapa sawit teridentifikasi berada pada fase transisi setengah matang "
            "(under-ripe) berdasarkan distribusi warna RGB-HSV."
        ),
    },
    "Matang": {
        "display_label": "MATANG",
        "color_key": "matang",
        "badge_color": "#E67E22",
        "description": (
            "Buah kelapa sawit teridentifikasi berada pada fase matang optimal (ripe) "
            "berdasarkan profil warna RGB-HSV."
        ),
    },
}


def validate_image_file(image_path: str | Path) -> tuple[int, int]:
    """Verify the uploaded file is a readable, non-corrupted image and return (width, height)."""
    try:
        with Image.open(image_path) as img:
            img.verify()
        with Image.open(image_path) as img:
            width, height = img.size
            if width <= 0 or height <= 0:
                raise ValueError("Dimensi gambar tidak valid.")
            return width, height
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("File gambar rusak atau tidak dapat didekode sebagai gambar.") from exc


def predict_maturity(image_path: str | Path) -> dict[str, Any]:
    """Run feature extraction and KNN prediction on an image file."""
    width, height = validate_image_file(image_path)
    bundle = load_model_bundle()
    model = bundle["model"]
    feature_mode = bundle["fitur"]

    mean_feat, hist_feat = extract_features_from_path(image_path)
    features = mean_feat if feature_mode == "rata-rata" else hist_feat

    # Ensure 2D shape (1, n_features) matching notebook model.predict([feat])
    feature_vector = np.asarray([features], dtype=np.float32)
    predicted_label = str(model.predict(feature_vector)[0])

    probabilities: dict[str, float] | None = None
    confidence: float | None = None
    supports_proba = hasattr(model, "predict_proba")

    if supports_proba:
        raw_probs = model.predict_proba(feature_vector)[0]
        class_names = [str(c) for c in model.classes_]
        prob_map = {cls: float(prob) for cls, prob in zip(class_names, raw_probs)}
        probabilities = {cls: prob_map.get(cls, 0.0) for cls in CLASS_ORDER}
        confidence = float(prob_map.get(predicted_label, max(raw_probs)))

    meta = CATEGORY_META.get(
        predicted_label,
        {
            "display_label": predicted_label.upper(),
            "color_key": "unknown",
            "badge_color": "#6B7280",
            "description": "Hasil klasifikasi dari model KNN.",
        },
    )

    return {
        "label": predicted_label,
        "display_label": meta["display_label"],
        "color_key": meta["color_key"],
        "badge_color": meta["badge_color"],
        "description": meta["description"],
        "supports_confidence": supports_proba,
        "confidence": confidence,
        "probabilities": probabilities,
        "image_dimensions": {"width": width, "height": height},
        "feature_set": feature_mode,
        "feature_dimension": int(feature_vector.shape[1]),
    }
