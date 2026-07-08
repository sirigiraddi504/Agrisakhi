"""
setup.py
---------
One-command project bootstrap for Agri Sakhi.

Steps:
  1. Check Python version
  2. Install dependencies (pip install -r requirements.txt)
  3. Create required folders
  4. Download datasets if missing (requires internet)
  5. Train models if model files are missing
  6. Initialize the SQLite database
  7. Start the Flask application

Usage:
    python setup.py
    python setup.py --no-install       # skip pip install
    python setup.py --no-download      # skip dataset download
    python setup.py --no-train         # skip model training
    python setup.py --no-run           # set everything up but don't start Flask
"""

import os
import sys
import subprocess
import argparse

ROOT = os.path.dirname(os.path.abspath(__file__))


def check_python_version():
    if sys.version_info < (3, 9):
        print(f"[!] Python 3.9+ is required. Found {sys.version}")
        sys.exit(1)
    print(f"[ok] Python version: {sys.version.split()[0]}")


def install_dependencies():
    print("Installing dependencies from requirements.txt ...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        cwd=ROOT, check=False,
    )


def create_folders():
    folders = [
        "models", "database", "uploads",
        "dataset/disease_dataset/train",
        "dataset/disease_dataset/validation",
        "dataset/disease_dataset/test",
    ]
    for folder in folders:
        os.makedirs(os.path.join(ROOT, folder), exist_ok=True)
    print("[ok] Required folders present.")


def download_datasets():
    print("Checking / downloading datasets ...")
    subprocess.run(
        [sys.executable, os.path.join(ROOT, "dataset", "download_datasets.py")],
        cwd=ROOT, check=False,
    )


def train_models_if_missing():
    crop_model = os.path.join(ROOT, "models", "crop_model.pkl")
    crop_encoder = os.path.join(ROOT, "models", "crop_encoder.pkl")
    if not (os.path.exists(crop_model) and os.path.exists(crop_encoder)):
        print("Training crop recommendation model ...")
        subprocess.run(
            [sys.executable, os.path.join(ROOT, "training", "train_crop_model.py")],
            cwd=ROOT, check=False,
        )
    else:
        print("[skip] Crop model already exists.")

    disease_model = os.path.join(ROOT, "models", "disease_model.keras")
    train_dir = os.path.join(ROOT, "dataset", "disease_dataset", "train")
    has_disease_images = os.path.isdir(train_dir) and any(
        os.path.isdir(os.path.join(train_dir, d)) for d in os.listdir(train_dir)
    )
    if not os.path.exists(disease_model):
        if has_disease_images:
            print("Training plant disease detection model (this can take a while) ...")
            subprocess.run(
                [sys.executable, os.path.join(ROOT, "training", "train_disease_model.py")],
                cwd=ROOT, check=False,
            )
        else:
            print(
                "[skip] Disease dataset not found under dataset/disease_dataset/train.\n"
                "        Run `python dataset/download_datasets.py` to fetch it, then "
                "`python training/train_disease_model.py`."
            )
    else:
        print("[skip] Disease model already exists.")


def init_database():
    print("Initializing database ...")
    sys.path.insert(0, ROOT)
    import app as agri_app
    agri_app.init_db()
    print("[ok] Database ready at database/database.db")


def run_app():
    print("\nStarting Flask application on http://localhost:5000 ...\n")
    subprocess.run([sys.executable, os.path.join(ROOT, "app.py")], cwd=ROOT, check=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-install", action="store_true")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--no-train", action="store_true")
    parser.add_argument("--no-run", action="store_true")
    args = parser.parse_args()

    check_python_version()
    create_folders()
    if not args.no_install:
        install_dependencies()
    if not args.no_download:
        download_datasets()
    if not args.no_train:
        train_models_if_missing()
    init_database()
    if not args.no_run:
        run_app()
