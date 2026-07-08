"""
crop_predictor.py
------------------
Loads the trained Random Forest crop-recommendation model and encoder,
and exposes a single `predict_crop()` function used by app.py.
"""

import os
import pickle

from utils.preprocessing import crop_features_to_array

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "crop_model.pkl")
ENCODER_PATH = os.path.join(MODELS_DIR, "crop_encoder.pkl")

# Minimal informational blurbs shown alongside a prediction.
CROP_INFO = {
    "rice": "A staple cereal crop that thrives in warm, humid conditions with standing water.",
    "maize": "A versatile cereal crop (corn) that prefers warm weather and well-drained soil.",
    "chickpea": "A cool-season legume, drought-tolerant, that fixes nitrogen in the soil.",
    "kidneybeans": "A legume crop needing moderate rainfall and well-drained loamy soil.",
    "pigeonpeas": "A drought-resistant legume commonly intercropped with cereals.",
    "mothbeans": "A hardy, drought-tolerant legume suited to arid and semi-arid regions.",
    "mungbean": "A short-duration legume valued for its nitrogen-fixing ability.",
    "blackgram": "A legume crop grown in warm climates, often used in crop rotation.",
    "lentil": "A cool-season legume rich in protein, grown in temperate climates.",
    "jute": "A fibre crop that needs high humidity and warm temperatures.",
    "cotton": "A fibre crop requiring a long frost-free period and moderate rainfall.",
    "coconut": "A tropical palm crop needing high humidity and sandy coastal soils.",
    "papaya": "A fast-growing tropical fruit crop sensitive to waterlogging.",
    "orange": "A citrus fruit crop preferring well-drained soil and a subtropical climate.",
    "apple": "A temperate fruit crop needing a distinct cold winter (chilling hours).",
    "grapes": "A fruit crop grown in a range of climates, sensitive to humidity-driven disease.",
    "muskmelon": "A warm-season vine crop needing well-drained sandy loam soil.",
    "watermelon": "A warm-season vine crop that needs plenty of sunshine and moderate water.",
    "banana": "A tropical fruit crop requiring high humidity and rich, well-drained soil.",
    "mango": "A tropical fruit tree crop tolerant of a range of soils, sensitive to frost.",
    "pomegranate": "A hardy fruit crop tolerant of drought and a range of soil types.",
    "coffee": "A shade-loving tropical crop requiring consistent rainfall and cool nights.",
}

_model = None
_encoder = None


def _load():
    global _model, _encoder
    if _model is None or _encoder is None:
        if not (os.path.exists(MODEL_PATH) and os.path.exists(ENCODER_PATH)):
            raise FileNotFoundError(
                "Crop model files not found. Run `python training/train_crop_model.py` "
                "first (or `python setup.py`)."
            )
        with open(MODEL_PATH, "rb") as f:
            _model = pickle.load(f)
        with open(ENCODER_PATH, "rb") as f:
            _encoder = pickle.load(f)
    return _model, _encoder


def predict_crop(cleaned_inputs: dict):
    """
    cleaned_inputs: dict with keys N, P, K, temperature, humidity, ph, rainfall
    Returns: dict with crop, confidence (0-100), info, top3 (list of (crop, confidence))
    """
    model, encoder = _load()
    X = crop_features_to_array(cleaned_inputs)

    probabilities = model.predict_proba(X)[0]
    top_idx = probabilities.argmax()
    crop_name = encoder.inverse_transform([top_idx])[0]
    confidence = round(float(probabilities[top_idx]) * 100, 2)

    # top-3 alternatives
    top3_idx = probabilities.argsort()[::-1][:3]
    top3 = [
        (encoder.inverse_transform([i])[0], round(float(probabilities[i]) * 100, 2))
        for i in top3_idx
    ]

    return {
        "crop": crop_name,
        "confidence": confidence,
        "info": CROP_INFO.get(crop_name, "A recommended crop for your soil and climate conditions."),
        "top3": top3,
    }
