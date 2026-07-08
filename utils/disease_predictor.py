"""
disease_predictor.py
----------------------
Loads the trained MobileNetV2-based Keras model and exposes a single
`predict_disease()` function used by app.py.

TensorFlow is imported lazily (inside functions) so the rest of the Flask app
(crop recommendation, history, etc.) keeps working even on a machine where
TensorFlow hasn't been installed yet.
"""

import os
import json

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "disease_model.keras")
CLASS_NAMES_PATH = os.path.join(MODELS_DIR, "class_names.json")

IMG_SIZE = (224, 224)

# Generic, human-readable descriptions / advice keyed by common PlantVillage class
# naming conventions (e.g. "Tomato___Early_blight"). Falls back to a generic
# message for any class not listed here.
DISEASE_INFO = {
    "healthy": {
        "description": "The leaf shows no visible signs of disease.",
        "advice": "Continue regular monitoring, balanced fertilization, and proper irrigation.",
    },
    "early_blight": {
        "description": "A fungal disease causing dark concentric-ring spots on lower/older leaves.",
        "advice": "Remove infected leaves, avoid overhead watering, rotate crops, and apply a recommended fungicide if severe.",
    },
    "late_blight": {
        "description": "A fast-spreading fungal/oomycete disease causing water-soaked, dark lesions.",
        "advice": "Remove and destroy infected plants promptly, improve air circulation, and apply appropriate fungicide.",
    },
    "bacterial_spot": {
        "description": "A bacterial infection causing small, dark, water-soaked spots on leaves and fruit.",
        "advice": "Use disease-free seed, avoid overhead irrigation, and apply copper-based bactericides if needed.",
    },
    "leaf_mold": {
        "description": "A fungal disease favored by high humidity, causing yellow spots and mold on leaf undersides.",
        "advice": "Improve ventilation, reduce humidity, and remove affected leaves.",
    },
    "septoria_leaf_spot": {
        "description": "A fungal disease causing small circular spots with dark borders and gray centers.",
        "advice": "Remove infected leaves, avoid wetting foliage, and rotate crops.",
    },
    "target_spot": {
        "description": "A fungal disease producing concentric ring lesions similar to a target.",
        "advice": "Improve air circulation, avoid leaf wetness, and apply fungicide if the infection spreads.",
    },
    "mosaic_virus": {
        "description": "A viral disease causing mottled light/dark green patterns on leaves.",
        "advice": "Remove and destroy infected plants; control aphids/insect vectors; use resistant varieties.",
    },
    "yellowleaf_curl_virus": {
        "description": "A viral disease (often whitefly-transmitted) causing yellowing and upward leaf curling.",
        "advice": "Control whitefly populations, remove infected plants, and use resistant varieties.",
    },
    "spider_mites": {
        "description": "Pest damage from tiny mites causing stippling, discoloration, and fine webbing.",
        "advice": "Increase humidity, use miticidal soap or oil, and introduce natural predators if possible.",
    },
}


def _lookup_info(class_name: str):
    key = class_name.lower()
    for token, info in DISEASE_INFO.items():
        if token in key:
            return info
    return {
        "description": "A plant health condition was detected in the uploaded leaf image.",
        "advice": "Consult a local agricultural extension officer for confirmation and treatment guidance.",
    }


_model = None
_class_names = None


def _load():
    global _model, _class_names
    if _model is None:
        if not (os.path.exists(MODEL_PATH) and os.path.exists(CLASS_NAMES_PATH)):
            raise FileNotFoundError(
                "Disease model files not found. Run `python training/train_disease_model.py` "
                "after downloading the dataset with `python dataset/download_datasets.py` "
                "(or `python setup.py`)."
            )
        import tensorflow as tf  # lazy import
        _model = tf.keras.models.load_model(MODEL_PATH)
        with open(CLASS_NAMES_PATH) as f:
            _class_names = json.load(f)
    return _model, _class_names


def preprocess_image(image_path: str) -> np.ndarray:
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    img = Image.open(image_path).convert("RGB").resize(IMG_SIZE)
    arr = np.array(img).astype("float32")
    arr = preprocess_input(arr)
    return np.expand_dims(arr, axis=0)


def predict_disease(image_path: str):
    model, class_names = _load()
    x = preprocess_image(image_path)

    probabilities = model.predict(x, verbose=0)[0]
    top_idx = int(probabilities.argmax())
    class_name = class_names[top_idx]
    confidence = round(float(probabilities[top_idx]) * 100, 2)
    info = _lookup_info(class_name)

    top3_idx = probabilities.argsort()[::-1][:3]
    top3 = [
        (class_names[i], round(float(probabilities[i]) * 100, 2)) for i in top3_idx
    ]

    return {
        "disease": class_name.replace("___", " - ").replace("_", " "),
        "confidence": confidence,
        "description": info["description"],
        "advice": info["advice"],
        "top3": top3,
    }
