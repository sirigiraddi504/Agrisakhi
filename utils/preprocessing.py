"""
preprocessing.py
-----------------
Shared preprocessing helpers for both the crop-recommendation and
disease-detection modules.
"""

import numpy as np

CROP_FEATURE_ORDER = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

# Reasonable real-world ranges used purely for input validation / user feedback
CROP_FEATURE_RANGES = {
    "N": (0, 200),
    "P": (0, 200),
    "K": (0, 250),
    "temperature": (-10, 55),
    "humidity": (0, 100),
    "ph": (0, 14),
    "rainfall": (0, 500),
}

IMG_SIZE = (224, 224)


def validate_crop_inputs(data: dict):
    """
    Validates a dict of crop feature inputs.
    Returns (cleaned_values_dict, list_of_errors)
    """
    errors = []
    cleaned = {}
    for feature in CROP_FEATURE_ORDER:
        raw_value = data.get(feature)
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            errors.append(f"'{feature}' must be a number.")
            continue

        low, high = CROP_FEATURE_RANGES[feature]
        if not (low <= value <= high):
            errors.append(f"'{feature}' should be between {low} and {high}.")
            continue

        cleaned[feature] = value

    return cleaned, errors


def crop_features_to_array(cleaned: dict) -> np.ndarray:
    return np.array([[cleaned[f] for f in CROP_FEATURE_ORDER]])


def allowed_image_file(filename: str) -> bool:
    allowed_ext = {"png", "jpg", "jpeg"}
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed_ext
