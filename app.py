"""
Agri Sakhi: Intelligent Agriculture System
--------------------------------------------
Flask application entry point.

Routes:
    /                    Home page
    /crop                Crop recommendation form + prediction
    /disease             Disease detection form + prediction (image upload)
    /history             Past predictions (crop + disease)
    /about               About page

Run:
    python app.py
"""

import os
import sqlite3
import uuid
from datetime import datetime

from flask import (
    Flask, render_template, request, redirect, url_for, flash, g
)
from werkzeug.utils import secure_filename

from utils.preprocessing import validate_crop_inputs, allowed_image_file
from utils.crop_predictor import predict_crop

ROOT = os.path.dirname(os.path.abspath(__file__))
DATABASE_DIR = os.path.join(ROOT, "database")
DATABASE_PATH = os.path.join(DATABASE_DIR, "database.db")
UPLOAD_FOLDER = os.path.join(ROOT, "uploads")

app = Flask(__name__)
app.secret_key = "agri-sakhi-secret-key-change-in-production"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB uploads


# --------------------------------------------------------------------------
# Database helpers
# --------------------------------------------------------------------------

def get_db():
    if "db" not in g:
        os.makedirs(DATABASE_DIR, exist_ok=True)
        g.db = sqlite3.connect(DATABASE_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(exception=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    os.makedirs(DATABASE_DIR, exist_ok=True)
    conn = sqlite3.connect(DATABASE_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS crop_predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            nitrogen REAL, phosphorus REAL, potassium REAL,
            temperature REAL, humidity REAL, ph REAL, rainfall REAL,
            recommended_crop TEXT NOT NULL,
            confidence REAL NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS disease_predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            image_filename TEXT NOT NULL,
            disease_detected TEXT NOT NULL,
            confidence REAL NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/crop", methods=["GET", "POST"])
def crop_prediction():
    result = None
    form_values = {}

    if request.method == "POST":
        form_values = request.form.to_dict()
        cleaned, errors = validate_crop_inputs(form_values)

        if errors:
            for e in errors:
                flash(e, "error")
        else:
            try:
                result = predict_crop(cleaned)
            except FileNotFoundError as e:
                flash(str(e), "error")
            else:
                db = get_db()
                db.execute(
                    """INSERT INTO crop_predictions
                       (created_at, nitrogen, phosphorus, potassium, temperature,
                        humidity, ph, rainfall, recommended_crop, confidence)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        datetime.now().isoformat(timespec="seconds"),
                        cleaned["N"], cleaned["P"], cleaned["K"],
                        cleaned["temperature"], cleaned["humidity"],
                        cleaned["ph"], cleaned["rainfall"],
                        result["crop"], result["confidence"],
                    ),
                )
                db.commit()

    return render_template(
        "crop_prediction.html", result=result, form_values=form_values
    )


@app.route("/disease", methods=["GET", "POST"])
def disease_detection():
    result = None
    image_url = None

    if request.method == "POST":
        file = request.files.get("leaf_image")

        if file is None or file.filename == "":
            flash("Please select a leaf image to upload.", "error")
        elif not allowed_image_file(file.filename):
            flash("Only PNG, JPG, and JPEG images are supported.", "error")
        else:
            os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
            safe_name = secure_filename(file.filename)
            unique_name = f"{uuid.uuid4().hex}_{safe_name}"
            save_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
            file.save(save_path)
            image_url = url_for("static_uploads", filename=unique_name)

            try:
                from utils.disease_predictor import predict_disease
                result = predict_disease(save_path)
            except FileNotFoundError as e:
                flash(str(e), "error")
            except ModuleNotFoundError:
                flash(
                    "TensorFlow is not installed. Run `pip install -r requirements.txt` "
                    "to enable disease detection.",
                    "error",
                )
            else:
                db = get_db()
                db.execute(
                    """INSERT INTO disease_predictions
                       (created_at, image_filename, disease_detected, confidence)
                       VALUES (?, ?, ?, ?)""",
                    (
                        datetime.now().isoformat(timespec="seconds"),
                        unique_name, result["disease"], result["confidence"],
                    ),
                )
                db.commit()

    return render_template(
        "disease_detection.html", result=result, image_url=image_url
    )


@app.route("/uploads/<path:filename>")
def static_uploads(filename):
    from flask import send_from_directory
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


@app.route("/result/<kind>/<int:row_id>")
def result_permalink(kind, row_id):
    db = get_db()
    if kind == "crop":
        row = db.execute(
            "SELECT * FROM crop_predictions WHERE id = ?", (row_id,)
        ).fetchone()
    elif kind == "disease":
        row = db.execute(
            "SELECT * FROM disease_predictions WHERE id = ?", (row_id,)
        ).fetchone()
    else:
        row = None

    if row is None:
        flash("Prediction record not found.", "error")
        return redirect(url_for("history"))

    return render_template("result.html", kind=kind, row=row)


@app.route("/history")

def history():
    db = get_db()
    crop_rows = db.execute(
        "SELECT * FROM crop_predictions ORDER BY id DESC LIMIT 50"
    ).fetchall()
    disease_rows = db.execute(
        "SELECT * FROM disease_predictions ORDER BY id DESC LIMIT 50"
    ).fetchall()
    return render_template(
        "history.html", crop_rows=crop_rows, disease_rows=disease_rows
    )


@app.route("/about")
def about():
    return render_template("about.html")


@app.errorhandler(404)
def not_found(e):
    return render_template("about.html"), 404


if __name__ == "__main__":
    init_db()
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    app.run(debug=True, host="0.0.0.0", port=5000)
else:
    # Ensure DB exists even when run via a WSGI server / import
    init_db()
