"""PalmSense — Oil Palm Maturity Detection Flask Application."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from utils.evaluation import load_evaluation_metrics
from utils.model_loader import load_model_bundle
from utils.prediction import predict_maturity

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    # Preload model & evaluation cache once on startup if available
    try:
        load_model_bundle()
    except FileNotFoundError:
        pass
    load_evaluation_metrics()

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_err: RequestEntityTooLarge):
        return (
            jsonify(
                {
                    "success": False,
                    "error": "Ukuran file melebihi batas maksimal 10 MB.",
                }
            ),
            413,
        )

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/evaluation")
    def evaluation():
        metrics = load_evaluation_metrics()
        if metrics is None:
            return (
                jsonify(
                    {
                        "available": False,
                        "message": (
                            "Data evaluasi pengujian belum tersedia. "
                            "Pastikan dataset pengujian tersedia dan jalankan 'python export_model.py'."
                        ),
                    }
                ),
                404,
            )
        return jsonify({"available": True, "data": metrics})

    @app.post("/predict")
    def predict():
        uploaded = request.files.get("image") or request.files.get("file")
        if uploaded is None or not uploaded.filename:
            return (
                jsonify(
                    {
                        "success": False,
                        "error": "Silakan pilih atau unggah file gambar terlebih dahulu.",
                    }
                ),
                400,
            )

        safe_name = secure_filename(uploaded.filename)
        if not safe_name:
            return (
                jsonify(
                    {
                        "success": False,
                        "error": "Nama file tidak valid.",
                    }
                ),
                400,
            )

        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            return (
                jsonify(
                    {
                        "success": False,
                        "error": (
                            f"Format file '{ext or 'tidak dikenal'}' tidak didukung. "
                            "Gunakan format JPG, JPEG, PNG, atau WEBP."
                        ),
                    }
                ),
                400,
            )

        temp_filename = f"{uuid.uuid4().hex}_{safe_name}"
        temp_path = UPLOAD_DIR / temp_filename

        try:
            uploaded.save(temp_path)
            if not temp_path.exists() or temp_path.stat().st_size == 0:
                return (
                    jsonify(
                        {
                            "success": False,
                            "error": "File gambar kosong atau gagal disimpan.",
                        }
                    ),
                    400,
                )

            result = predict_maturity(temp_path)
            return jsonify({"success": True, "result": result})
        except FileNotFoundError as exc:
            return jsonify({"success": False, "error": str(exc)}), 503
        except ValueError as exc:
            return jsonify({"success": False, "error": str(exc)}), 400
        except Exception as exc:
            return (
                jsonify(
                    {
                        "success": False,
                        "error": f"Terjadi kesalahan saat memproses prediksi: {exc}",
                    }
                ),
                500,
            )
        finally:
            if temp_path.exists():
                try:
                    os.remove(temp_path)
                except OSError:
                    pass

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
