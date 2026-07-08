"""
train_crop_model.py
--------------------
Trains the Random Forest crop-recommendation model.

Pipeline:
 1. Load dataset (prefers dataset/crop_dataset.csv, falls back to the bundled
    dataset/crop_dataset_sample.csv for demo purposes)
 2. Clean data / handle missing values
 3. Encode crop labels
 4. Split train/test
 5. Train RandomForestClassifier
 6. Evaluate accuracy
 7. Save model -> models/crop_model.pkl
 8. Save label encoder -> models/crop_encoder.pkl
 9. Write model_accuracy.txt
"""

import os
import sys
import json
import pickle

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(ROOT, "dataset")
MODELS_DIR = os.path.join(ROOT, "models")
REAL_CSV = os.path.join(DATASET_DIR, "crop_dataset.csv")
SAMPLE_CSV = os.path.join(DATASET_DIR, "crop_dataset_sample.csv")

FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
LABEL_COLUMN = "label"


def load_dataset():
    if os.path.exists(REAL_CSV):
        print(f"Loading real dataset: {REAL_CSV}")
        return pd.read_csv(REAL_CSV), True
    if os.path.exists(SAMPLE_CSV):
        print(
            f"[!] {REAL_CSV} not found. Falling back to bundled SAMPLE dataset: "
            f"{SAMPLE_CSV}\n"
            "    Run `python dataset/download_datasets.py` to fetch the real "
            "dataset for production-quality accuracy."
        )
        return pd.read_csv(SAMPLE_CSV), False
    raise FileNotFoundError(
        "No crop dataset found. Expected dataset/crop_dataset.csv or "
        "dataset/crop_dataset_sample.csv"
    )


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    missing_cols = [c for c in FEATURE_COLUMNS + [LABEL_COLUMN] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")

    # Drop exact duplicates
    df = df.drop_duplicates()

    # Handle missing values: impute numeric columns with median
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)

    df = df.dropna(subset=[LABEL_COLUMN])
    df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(str).str.strip().str.lower()

    return df


def train():
    os.makedirs(MODELS_DIR, exist_ok=True)

    df, is_real = load_dataset()
    df = clean_data(df)

    X = df[FEATURE_COLUMNS].values
    y_raw = df[LABEL_COLUMN].values

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)

    stratify = y if min(np.bincount(y)) >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, target_names=encoder.classes_, zero_division=0
    )

    print(f"\nTest Accuracy: {acc * 100:.2f}%\n")
    print(report)

    # Save model + encoder
    with open(os.path.join(MODELS_DIR, "crop_model.pkl"), "wb") as f:
        pickle.dump(model, f)
    with open(os.path.join(MODELS_DIR, "crop_encoder.pkl"), "wb") as f:
        pickle.dump(encoder, f)

    # Save feature column order alongside the model, so app.py never guesses it
    with open(os.path.join(MODELS_DIR, "crop_features.json"), "w") as f:
        json.dump({"features": FEATURE_COLUMNS}, f, indent=2)

    accuracy_path = os.path.join(ROOT, "model_accuracy.txt")
    with open(accuracy_path, "w") as f:
        f.write("Agri Sakhi - Crop Recommendation Model (Random Forest)\n")
        f.write("=" * 55 + "\n")
        f.write(f"Dataset used     : {'crop_dataset.csv (real)' if is_real else 'crop_dataset_sample.csv (bundled sample)'}\n")
        f.write(f"Training samples : {len(X_train)}\n")
        f.write(f"Test samples     : {len(X_test)}\n")
        f.write(f"Number of crops  : {len(encoder.classes_)}\n")
        f.write(f"Test Accuracy    : {acc * 100:.2f}%\n\n")
        f.write("Classification report:\n")
        f.write(report)

    print(f"\nSaved model      -> {os.path.join(MODELS_DIR, 'crop_model.pkl')}")
    print(f"Saved encoder    -> {os.path.join(MODELS_DIR, 'crop_encoder.pkl')}")
    print(f"Saved accuracy   -> {accuracy_path}")

    if not is_real:
        print(
            "\nNOTE: This model was trained on the small bundled SAMPLE dataset "
            "for demonstration purposes only.\n"
            "Run `python dataset/download_datasets.py` then re-run this script "
            "for a production-quality model."
        )

    return model, encoder, acc


if __name__ == "__main__":
    train()
