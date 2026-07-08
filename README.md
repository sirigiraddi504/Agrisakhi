# 🌾 Agri Sakhi: Intelligent Agriculture System

An AI-powered agriculture assistance platform combining:

1. **Crop Recommendation** — Random Forest classifier (N, P, K, temperature, humidity,
   soil pH, rainfall → recommended crop + confidence).
2. **Plant Disease Detection** — MobileNetV2 transfer-learning CNN (leaf image →
   disease name + confidence + prevention/treatment advice).

Built with Flask, scikit-learn, TensorFlow/Keras, SQLite, and Bootstrap.

> ⚠️ **Important, please read:** This project was built in an offline sandbox with no
> internet access, so the bundled crop model is trained on a small **sample** dataset
> (85 rows across 13 crops) so the whole app runs immediately, and the disease-detection
> module ships **untrained** (no PlantVillage images/weights could be downloaded here).
> Run `python setup.py` (or the two commands in step 4 below) **on your own machine with
> internet access** to fetch the real ~2200-row Kaggle crop dataset, the PlantVillage
> image dataset, and train a production-quality disease model. Everything is wired up
> and tested end-to-end — only the "download real data over the internet" step needs to
> happen on a connected machine.

---

## Features

- 🌱 Crop recommendation from 7 soil/climate inputs, with confidence % and top-3 alternatives
- 📷 Leaf image upload for disease detection, with description + treatment advice
- 🗄️ SQLite-backed history of every prediction, with permalink result pages
- 🎨 Responsive Bootstrap 5 UI (Home, Crop, Disease, History, About)
- 🔁 Fully scripted setup: dependency install, dataset download, model training, DB init

## Technologies Used

| Layer | Technology |
|---|---|
| Backend | Python 3, Flask |
| Machine Learning | scikit-learn (Random Forest) |
| Deep Learning | TensorFlow / Keras (MobileNetV2 transfer learning) |
| Database | SQLite |
| Frontend | HTML5, CSS3, Bootstrap 5, vanilla JS |
| Image handling | Pillow |

## Project Structure

```
AgriSakhi_Project/
├── app.py                     Flask application
├── requirements.txt
├── README.md
├── setup.py                   One-command bootstrap (install/download/train/run)
├── run.bat / run.sh
├── models/                    crop_model.pkl, crop_encoder.pkl, disease_model.keras, class_names.json
├── database/                  database.db (SQLite, created automatically)
├── dataset/
│   ├── crop_dataset_sample.csv   bundled sample data (used if crop_dataset.csv absent)
│   ├── crop_dataset.csv          real dataset (fetch via download_datasets.py)
│   ├── download_datasets.py
│   └── disease_dataset/{train,validation,test}/<class>/*.jpg
├── training/
│   ├── train_crop_model.py
│   └── train_disease_model.py
├── utils/
│   ├── preprocessing.py
│   ├── crop_predictor.py
│   └── disease_predictor.py
├── templates/                 index, crop_prediction, disease_detection, result, history, about
├── static/{css,js,images}
├── uploads/                   uploaded leaf images
└── documentation/             architecture & dataflow diagrams, report summary
```

## Installation & Setup

### Requirements
- Python 3.9+
- Internet connection (only needed once, for step 4 below)

### Steps

1. **Extract the ZIP** and open a terminal in the `AgriSakhi_Project` folder.
2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   ```
3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
4. **Download real datasets and train models** (needs internet; skip to use the bundled
   sample crop model and the untrained disease model)
   ```bash
   python dataset/download_datasets.py
   python training/train_crop_model.py
   python training/train_disease_model.py
   ```
5. **Run the app**
   ```bash
   python app.py
   ```
   or simply run everything (install + download + train + start) in one go:
   ```bash
   python setup.py
   ```
6. Open **http://localhost:5000** in your browser.

`run.bat` (Windows) / `run.sh` (Mac/Linux) are shortcuts that call `python setup.py`.

## Dataset Details

- **Crop Recommendation:** 7 numeric features (N, P, K, temperature, humidity, ph,
  rainfall) → crop label. The real public dataset (~2200 rows / 22 crops, the well-known
  Kaggle "Crop Recommendation Dataset") is fetched by `dataset/download_datasets.py`.
  A small bundled `crop_dataset_sample.csv` lets the app run immediately without internet.
- **Plant Disease Detection:** leaf images organized by class folder (PlantVillage-style),
  split into `train/validation/test`. Fetched via `kagglehub` by the same download script.

See `dataset/README.md` for full details.

## Model Training Process

- **Crop model:** load CSV → clean/impute missing values → label-encode crop names →
  80/20 train/test split → `RandomForestClassifier(n_estimators=200)` → evaluate accuracy
  → save `models/crop_model.pkl`, `models/crop_encoder.pkl`, and `model_accuracy.txt`.
- **Disease model:** `ImageDataGenerator` for augmentation/normalization →
  MobileNetV2 (ImageNet weights, frozen) + custom classification head → train head →
  unfreeze top 30 layers and fine-tune at low learning rate → evaluate on the test split
  → save `models/disease_model.keras`, `models/class_names.json`, `disease_accuracy.txt`.

## How to Run the Application

```bash
python app.py
```
Then visit `http://localhost:5000`:
- **Home** — overview and quick links
- **Crop Recommendation** — enter soil/climate values, get a recommendation
- **Disease Detection** — upload a leaf photo, get a diagnosis
- **History** — browse every past prediction, with permalink detail pages
- **About** — project overview

## Screenshots

_Add your own screenshots here after running the app locally, e.g._
`documentation/screenshot_home.png`, `documentation/screenshot_crop.png`, etc.

## Future Improvements

- Fertilizer recommendation module based on soil nutrient deficiencies
- Real-time weather API integration for climate-aware recommendations
- Mobile app / PWA support for offline field use
- Multilingual UI for regional accessibility
- Real-time IoT sensor integration for live soil data
- User accounts so history is scoped per-farmer rather than global

## License

Built for academic/educational purposes (VTU B.E. project, Jain College of Engineering
and Technology, Hubballi). Adapt and reuse as needed for your own project.
