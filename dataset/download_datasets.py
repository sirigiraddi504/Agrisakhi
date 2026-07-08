"""
download_datasets.py
---------------------
Downloads the REAL public datasets used by Agri Sakhi:

1. Crop Recommendation Dataset (N, P, K, temperature, humidity, ph, rainfall, label)
   -> saved as dataset/crop_dataset.csv

2. PlantVillage plant-disease image dataset
   -> saved / split into dataset/disease_dataset/{train,validation,test}/<class>/*.jpg

This script requires an internet connection. It is safe to re-run; it skips any
step whose target already exists.

Usage:
    python dataset/download_datasets.py
    python dataset/download_datasets.py --skip-images   # crop data only (fast)
"""

import os
import sys
import json
import shutil
import argparse
import random
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CROP_CSV = os.path.join(HERE, "crop_dataset.csv")
DISEASE_DIR = os.path.join(HERE, "disease_dataset")

# A handful of known public mirrors of the classic Kaggle
# "Crop Recommendation Dataset" (Atharva Ingle). If one mirror is down/renamed,
# the script tries the next.
CROP_CSV_MIRRORS = [
    "https://raw.githubusercontent.com/Gladiator07/Harvestify/master/Data-processed/crop_recommendation.csv",
    "https://raw.githubusercontent.com/aishwaryaB2004/Crop-Recommendation-System/main/Crop_recommendation.csv",
]


def download_crop_csv():
    if os.path.exists(CROP_CSV):
        print(f"[skip] {CROP_CSV} already exists")
        return True
    for url in CROP_CSV_MIRRORS:
        try:
            print(f"Trying {url} ...")
            urllib.request.urlretrieve(url, CROP_CSV)
            print(f"[ok] downloaded crop dataset -> {CROP_CSV}")
            return True
        except Exception as e:
            print(f"  failed: {e}")
    print(
        "\n[!] Could not auto-download the crop dataset from the built-in mirrors.\n"
        "    Please download it manually, e.g. from Kaggle:\n"
        "    https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset\n"
        f"    and save it as: {CROP_CSV}\n"
    )
    return False


def download_disease_dataset(train_split=0.7, val_split=0.15):
    """
    Downloads the PlantVillage dataset via kagglehub (preferred) and splits it into
    train/validation/test folders expected by training/train_disease_model.py.
    """
    os.makedirs(DISEASE_DIR, exist_ok=True)
    try:
        import kagglehub
    except ImportError:
        print(
            "\n[!] The 'kagglehub' package is required to auto-download the "
            "PlantVillage image dataset.\n"
            "    Install it with:  pip install kagglehub\n"
            "    Then re-run this script, or download the dataset manually from:\n"
            "    https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset\n"
            f"    and place class folders under: {DISEASE_DIR}/train/<class_name>/*.jpg\n"
        )
        return False

    print("Downloading PlantVillage dataset via kagglehub (this can take a while)...")
    try:
        path = kagglehub.dataset_download("abdallahalidev/plantvillage-dataset")
    except Exception as e:
        print(f"[!] kagglehub download failed: {e}")
        print(
            "    Download manually from "
            "https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset "
            f"and place class folders under: {DISEASE_DIR}/train/<class_name>/*.jpg"
        )
        return False

    # Locate the folder that actually contains class sub-folders of images
    candidate_root = None
    for root, dirs, files in os.walk(path):
        image_dirs = [d for d in dirs if not d.startswith(".")]
        if image_dirs and any(
            f.lower().endswith((".jpg", ".jpeg", ".png"))
            for d in image_dirs
            for f in os.listdir(os.path.join(root, d))[:5]
        ):
            candidate_root = root
            break
    if candidate_root is None:
        print("[!] Could not locate class-image folders inside the downloaded dataset.")
        return False

    class_dirs = [
        d for d in os.listdir(candidate_root)
        if os.path.isdir(os.path.join(candidate_root, d))
    ]
    print(f"Found {len(class_dirs)} classes. Splitting into train/validation/test ...")

    random.seed(42)
    for cls in class_dirs:
        src_dir = os.path.join(candidate_root, cls)
        images = [
            f for f in os.listdir(src_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        random.shuffle(images)
        n = len(images)
        n_train = int(n * train_split)
        n_val = int(n * val_split)
        splits = {
            "train": images[:n_train],
            "validation": images[n_train:n_train + n_val],
            "test": images[n_train + n_val:],
        }
        for split_name, files in splits.items():
            out_dir = os.path.join(DISEASE_DIR, split_name, cls)
            os.makedirs(out_dir, exist_ok=True)
            for f in files:
                shutil.copy(os.path.join(src_dir, f), os.path.join(out_dir, f))

    print(f"[ok] Disease dataset ready under {DISEASE_DIR}")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-images", action="store_true", help="Only download the crop CSV")
    args = parser.parse_args()

    ok1 = download_crop_csv()
    ok2 = True
    if not args.skip_images:
        ok2 = download_disease_dataset()

    if ok1 and ok2:
        print("\nAll datasets are ready.")
    else:
        print("\nSome datasets need manual setup — see messages above.")
        sys.exit(1)
