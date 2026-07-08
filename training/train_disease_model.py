"""
train_disease_model.py
-----------------------
Trains the plant-disease CNN using MobileNetV2 transfer learning.

Pipeline:
 1. Load images from dataset/disease_dataset/{train,validation,test}
 2. Resize + normalize + augment
 3. Build MobileNetV2 (ImageNet weights) + custom classification head
 4. Train (frozen base) then optionally fine-tune top layers
 5. Evaluate on the test split
 6. Save best model  -> models/disease_model.keras
 7. Save class names  -> models/class_names.json
 8. Write disease_accuracy.txt

Requires: tensorflow >= 2.12 (pip install -r requirements.txt)
Requires internet the FIRST time it runs, to download ImageNet MobileNetV2 weights.
"""

import os
import sys
import json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(ROOT, "dataset", "disease_dataset")
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VAL_DIR = os.path.join(DATASET_DIR, "validation")
TEST_DIR = os.path.join(DATASET_DIR, "test")
MODELS_DIR = os.path.join(ROOT, "models")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS_HEAD = 10
EPOCHS_FINE_TUNE = 5


def _count_classes(directory):
    if not os.path.isdir(directory):
        return []
    return sorted(
        d for d in os.listdir(directory)
        if os.path.isdir(os.path.join(directory, d)) and not d.startswith(".")
    )


def check_dataset_ready():
    classes = _count_classes(TRAIN_DIR)
    if len(classes) < 2:
        print(
            "\n[!] Disease dataset not found or incomplete.\n"
            f"    Expected class sub-folders with images inside: {TRAIN_DIR}\n"
            "    Run `python dataset/download_datasets.py` first (requires internet),\n"
            "    or manually place a labeled leaf-image dataset (e.g. PlantVillage) "
            "there.\n"
        )
        return False
    return True


def train():
    if not check_dataset_ready():
        sys.exit(1)

    import tensorflow as tf
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from tensorflow.keras import layers, models, callbacks

    os.makedirs(MODELS_DIR, exist_ok=True)

    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=25,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.1,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode="nearest",
    )
    val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

    val_dir = VAL_DIR if os.path.isdir(VAL_DIR) and _count_classes(VAL_DIR) else TRAIN_DIR

    train_gen = train_datagen.flow_from_directory(
        TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode="categorical"
    )
    val_gen = val_datagen.flow_from_directory(
        val_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode="categorical"
    )

    class_indices = train_gen.class_indices  # {class_name: index}
    class_names = [None] * len(class_indices)
    for name, idx in class_indices.items():
        class_names[idx] = name
    num_classes = len(class_names)
    print(f"Found {num_classes} classes: {class_names}")

    base_model = MobileNetV2(
        input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet"
    )
    base_model.trainable = False

    inputs = layers.Input(shape=(*IMG_SIZE, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = models.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    checkpoint_path = os.path.join(MODELS_DIR, "disease_model.keras")
    cbs = [
        callbacks.ModelCheckpoint(checkpoint_path, save_best_only=True, monitor="val_accuracy"),
        callbacks.EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True),
    ]

    print("\n--- Phase 1: training classification head (base frozen) ---")
    model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS_HEAD, callbacks=cbs)

    print("\n--- Phase 2: fine-tuning top layers of MobileNetV2 ---")
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS_FINE_TUNE, callbacks=cbs)

    # Final evaluation on test set (if present), else validation set
    eval_dir = TEST_DIR if os.path.isdir(TEST_DIR) and _count_classes(TEST_DIR) else val_dir
    eval_gen = val_datagen.flow_from_directory(
        eval_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode="categorical", shuffle=False
    )
    loss, acc = model.evaluate(eval_gen)
    print(f"\nFinal evaluation accuracy: {acc * 100:.2f}%")

    model.save(checkpoint_path)
    with open(os.path.join(MODELS_DIR, "class_names.json"), "w") as f:
        json.dump(class_names, f, indent=2)

    accuracy_path = os.path.join(ROOT, "disease_accuracy.txt")
    with open(accuracy_path, "w") as f:
        f.write("Agri Sakhi - Plant Disease Detection Model (MobileNetV2 transfer learning)\n")
        f.write("=" * 70 + "\n")
        f.write(f"Number of classes : {num_classes}\n")
        f.write(f"Classes           : {class_names}\n")
        f.write(f"Evaluation loss   : {loss:.4f}\n")
        f.write(f"Evaluation acc.   : {acc * 100:.2f}%\n")

    print(f"Saved model  -> {checkpoint_path}")
    print(f"Saved classes -> {os.path.join(MODELS_DIR, 'class_names.json')}")
    print(f"Saved accuracy -> {accuracy_path}")


if __name__ == "__main__":
    train()
