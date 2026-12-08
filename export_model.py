"""Reproducible model and evaluation exporter matching klasifikasi_sawit_knn.ipynb.

Reads dataset_sawit.zip directly, executes the exact deduplication, stratified
70/20/10 split, validation model selection, and test evaluation from the notebook,
and exports:
  - models/model_sawit_knn.joblib
  - models/evaluation_metrics.json
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils.preprocessing import CLASS_ORDER, extract_features_from_path

BASE_DIR = Path(__file__).resolve().parent
DATASET_ZIP = BASE_DIR / "dataset_sawit.zip"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "model_sawit_knn.joblib"
EVAL_PATH = MODELS_DIR / "evaluation_metrics.json"

LABELS = {"unripe": "Mentah", "underripe": "Setengah Matang", "ripe": "Matang"}
SPLITS = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "test": "test",
    "testing": "test",
}


def _norm(text: str) -> str:
    return re.sub(r"[^a-z]", "", text.lower())


def load_dataset_dataframe(extract_dir: Path) -> pd.DataFrame:
    """Walk extracted dataset directory, deduplicate by MD5, and map class labels."""
    rows, seen = [], set()
    for root, _, files in os.walk(extract_dir):
        parts = [_norm(p) for p in os.path.relpath(root, extract_dir).split(os.sep)]
        label = next((LABELS[p] for p in reversed(parts) if p in LABELS), None)
        split = next((SPLITS[p] for p in parts if p in SPLITS), None)
        if label is None:
            continue
        for fname in sorted(files):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                continue
            fpath = os.path.join(root, fname)
            with open(fpath, "rb") as fh:
                digest = hashlib.md5(fh.read()).hexdigest()
            if digest not in seen:
                seen.add(digest)
                rows.append((fpath, label, split))

    df = pd.DataFrame(rows, columns=["path", "label", "split"])
    if df.empty or df.label.nunique() < 3:
        raise ValueError("Tiga folder kelas tidak ditemukan di dalam dataset.")
    return df


def assign_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Use existing train/val/test folders if complete; otherwise stratified 70/20/10."""
    if set(df.split.dropna()) == {"train", "val", "test"} and df.split.notna().all():
        split_source = "Pembagian bawaan dataset"
    else:
        train, rest = train_test_split(
            df, test_size=0.3, stratify=df.label, random_state=42
        )
        val, test = train_test_split(
            rest, test_size=1 / 3, stratify=rest.label, random_state=42
        )
        for name, part in [("train", train), ("val", val), ("test", test)]:
            df.loc[part.index, "split"] = name
        split_source = "Stratified 70/20/10 (random_state=42)"
    df.attrs["split_source"] = split_source
    return df


def export_all() -> None:
    if not DATASET_ZIP.exists():
        raise FileNotFoundError(f"Dataset zip tidak ditemukan: {DATASET_ZIP}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        with zipfile.ZipFile(DATASET_ZIP, "r") as zf:
            zf.extractall(tmpdir)

        df = assign_splits(load_dataset_dataframe(Path(tmpdir)))

        feats = [extract_features_from_path(p) for p in df.path]
        x_sets = {
            "rata-rata": np.array([f[0] for f in feats]),
            "rata-rata+histogram": np.array([f[1] for f in feats]),
        }
        y = df.label.to_numpy()
        tr, va, te = [(df.split == s).to_numpy() for s in ("train", "val", "test")]

        # Validation hyperparameter selection (exact grid from notebook)
        val_results = []
        for feat_name, data in x_sets.items():
            for k in [3, 5, 7, 9, 11]:
                for weights in ["uniform", "distance"]:
                    candidate = make_pipeline(
                        StandardScaler(), KNeighborsClassifier(k, weights=weights)
                    )
                    pred_val = candidate.fit(data[tr], y[tr]).predict(data[va])
                    val_results.append(
                        {
                            "fitur": feat_name,
                            "k": int(k),
                            "bobot": weights,
                            "akurasi_val": float(accuracy_score(y[va], pred_val)),
                            "f1_val": float(
                                f1_score(y[va], pred_val, average="macro")
                            ),
                        }
                    )

        res_df = pd.DataFrame(val_results).sort_values(
            ["f1_val", "akurasi_val"], ascending=False
        )
        best = res_df.iloc[0]

        # Final model training on train split & evaluation on test split
        best_feat = str(best["fitur"])
        best_k = int(best["k"])
        best_weights = str(best["bobot"])

        model = make_pipeline(
            StandardScaler(), KNeighborsClassifier(best_k, weights=best_weights)
        )
        model.fit(x_sets[best_feat][tr], y[tr])
        pred_test = model.predict(x_sets[best_feat][te])

        # Save joblib artifact matching notebook cell 14
        joblib.dump(
            {
                "model": model,
                "fitur": best_feat,
                "classes": CLASS_ORDER,
                "k": best_k,
                "weights": best_weights,
            },
            MODEL_PATH,
        )

        # Build structured evaluation metrics JSON
        y_true_test = y[te]
        total_test = int(len(y_true_test))
        correct_test = int((pred_test == y_true_test).sum())
        incorrect_test = total_test - correct_test

        report_dict = classification_report(
            y_true_test, pred_test, labels=CLASS_ORDER, output_dict=True, zero_division=0
        )
        cm = confusion_matrix(y_true_test, pred_test, labels=CLASS_ORDER)

        class_counts = {
            cls: int((df.label == cls).sum()) for cls in CLASS_ORDER
        }
        split_counts = {
            s: {cls: int(((df.split == s) & (df.label == cls)).sum()) for cls in CLASS_ORDER}
            for s in ("train", "val", "test")
        }

        eval_payload = {
            "source": "klasifikasi_sawit_knn.ipynb",
            "dataset": {
                "total_unique_images": int(len(df)),
                "excluded_classes": ["Over-ripe"],
                "split_method": df.attrs["split_source"],
                "class_counts": class_counts,
                "split_counts": split_counts,
            },
            "model_config": {
                "feature_extractor": "RGB-HSV Color & 3D HSV Histogram (OpenCV)",
                "feature_set": best_feat,
                "feature_dimension": int(x_sets[best_feat].shape[1]),
                "image_resize": [256, 256],
                "center_crop": "60% tengah ([51:205, 51:205], 154x154 px)",
                "scaler": "StandardScaler",
                "classifier": "KNeighborsClassifier",
                "n_neighbors": best_k,
                "weights": best_weights,
                "metric": "minkowski (p=2 / Euclidean)",
                "supports_predict_proba": bool(hasattr(model, "predict_proba")),
            },
            "summary_metrics": {
                "accuracy": float(accuracy_score(y_true_test, pred_test)),
                "precision_macro": float(
                    precision_score(
                        y_true_test, pred_test, labels=CLASS_ORDER, average="macro", zero_division=0
                    )
                ),
                "recall_macro": float(
                    recall_score(
                        y_true_test, pred_test, labels=CLASS_ORDER, average="macro", zero_division=0
                    )
                ),
                "f1_macro": float(
                    f1_score(
                        y_true_test, pred_test, labels=CLASS_ORDER, average="macro", zero_division=0
                    )
                ),
                "precision_weighted": float(report_dict["weighted avg"]["precision"]),
                "recall_weighted": float(report_dict["weighted avg"]["recall"]),
                "f1_weighted": float(report_dict["weighted avg"]["f1-score"]),
                "test_samples": total_test,
                "correct_predictions": correct_test,
                "incorrect_predictions": incorrect_test,
            },
            "confusion_matrix": {
                "labels": CLASS_ORDER,
                "matrix": cm.tolist(),
            },
            "classification_report": [
                {
                    "class": cls,
                    "precision": float(report_dict[cls]["precision"]),
                    "recall": float(report_dict[cls]["recall"]),
                    "f1_score": float(report_dict[cls]["f1-score"]),
                    "support": int(report_dict[cls]["support"]),
                }
                for cls in CLASS_ORDER
            ],
            "averages": {
                "macro_avg": {
                    "precision": float(report_dict["macro avg"]["precision"]),
                    "recall": float(report_dict["macro avg"]["recall"]),
                    "f1_score": float(report_dict["macro avg"]["f1-score"]),
                    "support": int(report_dict["macro avg"]["support"]),
                },
                "weighted_avg": {
                    "precision": float(report_dict["weighted avg"]["precision"]),
                    "recall": float(report_dict["weighted avg"]["recall"]),
                    "f1_score": float(report_dict["weighted avg"]["f1-score"]),
                    "support": int(report_dict["weighted avg"]["support"]),
                },
            },
            "validation_top_configs": res_df.head(8).to_dict(orient="records"),
        }

        with open(EVAL_PATH, "w", encoding="utf-8") as fh:
            json.dump(eval_payload, fh, indent=2, ensure_ascii=False)

        print(f"Model berhasil diekspor ke: {MODEL_PATH}")
        print(f"Evaluasi berhasil diekspor ke: {EVAL_PATH}")
        print(f"Fitur terpilih: {best_feat}, k={best_k}, weights={best_weights}")
        print(f"Akurasi test: {eval_payload['summary_metrics']['accuracy']:.4%}")


if __name__ == "__main__":
    export_all()
