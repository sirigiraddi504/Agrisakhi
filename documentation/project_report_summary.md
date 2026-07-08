# Project Report Summary

**Title:** Agri Sakhi : Intelligent Agriculture System
**Institution:** Jain College of Engineering and Technology, Hubballi (VTU, Belagavi)
**Academic Year:** 2025–2026

## Problem
Farmers often select crops without scientific analysis of soil/climate parameters, and
plant diseases are typically identified late through manual inspection — both leading to
reduced yield and higher losses.

## Proposed Solution
An integrated web platform with two AI modules:

1. **Crop Recommendation** — a Random Forest classifier that takes soil nutrients
   (N, P, K), temperature, humidity, soil pH, and rainfall, and recommends the most
   suitable crop with a confidence score.
2. **Plant Disease Detection** — a MobileNetV2-based CNN (transfer learning) that
   classifies a photographed leaf into a disease category (or healthy) and returns
   prevention/treatment guidance.

## System Architecture
Farmer input (soil/climate data or a leaf photo) → preprocessing → the relevant
ML/DL model → recommendation or diagnosis → result shown to the user and stored in a
SQLite database for historical reference.

## This Implementation
This codebase implements the system end-to-end: a Flask web app, SQLite database,
Bootstrap frontend, a trained Random Forest crop model (bundled sample dataset;
swap in the real Kaggle crop-recommendation dataset via `dataset/download_datasets.py`
for production accuracy), and a complete MobileNetV2 training pipeline for disease
detection that runs once a labeled leaf-image dataset (e.g. PlantVillage) is downloaded
locally.

See `README.md` in the project root for full setup and run instructions, and
`dataset/README.md` for details on the sample vs. real datasets.
