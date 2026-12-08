"""Image preprocessing and RGB-HSV feature extraction matching klasifikasi_sawit_knn.ipynb."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

IMAGE_SIZE = (256, 256)
CROP_SLICE = slice(51, 205)  # Center 60% crop (154x154 out of 256x256)
CLASS_ORDER = ["Mentah", "Setengah Matang", "Matang"]


def extract_features_from_bgr(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract 7-dim RGB-HSV mean features and 79-dim mean+histogram features from a BGR image."""
    if img is None or img.size == 0:
        raise ValueError("Gambar tidak terbaca atau kosong.")
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("Format channel gambar tidak valid (harus 3 channel BGR).")

    resized = cv2.resize(img, IMAGE_SIZE)[CROP_SLICE, CROP_SLICE]
    normalized = resized.astype(np.float32) / 255.0

    rgb = normalized[:, :, ::-1].reshape(-1, 3).mean(axis=0)
    hsv = cv2.cvtColor(normalized, cv2.COLOR_BGR2HSV)  # H: 0-360, S & V: 0-1
    h, s, v = cv2.split(hsv)
    rad = np.deg2rad(h)

    mean_features = np.r_[
        rgb,
        np.sin(rad).mean(),
        np.cos(rad).mean(),
        s.mean(),
        v.mean(),
    ]
    hist = cv2.calcHist(
        [hsv], [0, 1, 2], None, [8, 3, 3], [0, 360, 0, 1.01, 0, 1.01]
    ).ravel()
    hist_sum = hist.sum()
    hist_norm = hist / hist_sum if hist_sum > 0 else hist
    combined_features = np.r_[mean_features, hist_norm]
    return mean_features, combined_features


def extract_features_from_path(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read an image from disk with OpenCV and extract RGB-HSV features."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Gambar tidak terbaca: {path}")
    return extract_features_from_bgr(img)
