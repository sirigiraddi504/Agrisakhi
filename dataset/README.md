# Dataset Folder

## Crop Recommendation Data

- `crop_dataset_sample.csv` — a small, hand-built **sample** dataset (13 crops, ~85 rows)
  bundled with this project so the app and training pipeline run immediately out of the
  box for demonstration/testing. It is realistic in shape (same columns as the real
  dataset) but is **not** the full real-world dataset and should not be used to judge
  final model accuracy.
- `crop_dataset.csv` — this is the **real** dataset the training script prefers. Run:

  ```
  python dataset/download_datasets.py
  ```

  on a machine with internet access to fetch the real public Kaggle-style
  "Crop Recommendation Dataset" (~2200 rows, 22 crops: N, P, K, temperature,
  humidity, ph, rainfall, label). If `crop_dataset.csv` is present,
  `training/train_crop_model.py` will always use it instead of the sample file.

## Plant Disease Data

- `disease_dataset/train`, `disease_dataset/validation`, `disease_dataset/test` —
  expected to contain one sub-folder per class (e.g. `Tomato___Early_blight`,
  `Potato___healthy`, ...) filled with leaf images, in the standard
  Keras `flow_from_directory` layout.
- These folders are **empty** in this ZIP because the PlantVillage dataset is several
  GB of images and can't be bundled or downloaded from this offline build
  environment. Run `python dataset/download_datasets.py` on a machine with internet
  to populate them automatically (via `kagglehub`/`kaggle` API or a public mirror),
  or place your own leaf-image dataset in this structure.
- `training/train_disease_model.py` will refuse to run (with a clear message) until
  it finds at least 2 classes with images inside `train/`.
