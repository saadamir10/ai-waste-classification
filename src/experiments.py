"""
Comparison experiments for the evaluation chapter (run after the combined model is trained).

1. Per-source accuracy of the combined (version 2) model on its held-out test set.
   Images from RealWaste are real landfill photos, so this doubles as the
   real-world test.
2. Version 1 (TrashNet-only model) vs version 2 on the same test images.
   TrashNet-source test images are left out of this comparison because some of
   them were in version 1's training data.
3. A small CNN trained from scratch on the same split, as a baseline that shows
   what transfer learning adds.

Usage (from the project root):
    python src/experiments.py              # all three
    python src/experiments.py --skip-scratch
Outputs: results/experiments/experiments.json and experiments.md
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import tensorflow as tf
import keras
from sklearn.metrics import accuracy_score, f1_score

import config
from src import data

OUT_DIR = config.RESULTS_DIR / "experiments"
SOURCES = ("trashnet", "realwaste", "garbage12")


def source_of(path: str) -> str:
    """The source dataset is the file-name prefix written by build_dataset.py."""
    return Path(path).name.split("_")[0]


def predict(model: keras.Model, split: data.Split, img_size: int = config.IMG_SIZE) -> np.ndarray:
    """Return predicted class indices for every image of a split."""
    ds = data.make_dataset(split, training=False)
    if img_size != config.IMG_SIZE:
        ds = ds.map(lambda x, y: (tf.image.resize(x, (img_size, img_size)), y))
    return np.argmax(model.predict(ds, verbose=0), axis=1)


def scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {"n": int(len(y_true)),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4)}


def per_source(y_true, y_pred, sources) -> dict:
    out = {}
    for s in SOURCES:
        mask = sources == s
        if mask.any():
            out[s] = scores(y_true[mask], y_pred[mask])
    return out


def build_scratch_cnn(img_size: int) -> keras.Model:
    """A small, conventional CNN (four conv blocks) trained with no pre-training."""
    aug = keras.Sequential([keras.layers.RandomFlip("horizontal"), keras.layers.RandomRotation(0.1),
                            keras.layers.RandomZoom(0.1)])
    inputs = keras.Input((img_size, img_size, 3))
    x = aug(inputs)
    x = keras.layers.Rescaling(1 / 255.0)(x)
    for filters in (32, 64, 128, 128):
        x = keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.MaxPooling2D()(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.3)(x)
    outputs = keras.layers.Dense(config.NUM_CLASSES, activation="softmax")(x)
    model = keras.Model(inputs, outputs, name="scratch_cnn")
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def run_scratch(splits: dict, img_size: int = 128, epochs: int = 25) -> dict:
    """Train the from-scratch baseline on the combined training split and test it."""
    resize = lambda x, y: (tf.image.resize(x, (img_size, img_size)), y)
    train_ds = data.make_dataset(splits["train"], training=True).map(resize)
    val_ds = data.make_dataset(splits["val"], training=False).map(resize)
    model = build_scratch_cnn(img_size)
    weights = data.compute_class_weights(splits["train"].labels)
    start = time.time()
    hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, class_weight=weights, verbose=2,
                     callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
    minutes = (time.time() - start) / 60
    y_pred = predict(model, splits["test"], img_size)
    result = scores(splits["test"].labels, y_pred)
    result.update({"epochs_run": len(hist.history["loss"]), "train_minutes": round(minutes, 1),
                   "parameters": int(model.count_params()), "input_size": img_size})
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--skip-scratch", action="store_true", help="skip the from-scratch CNN baseline")
    args = parser.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    splits = data.load_splits(dataset="combined")
    test = splits["test"]
    y_true = np.asarray(test.labels)
    sources = np.array([source_of(p) for p in test.paths])
    results = {"test_images_per_source": {s: int((sources == s).sum()) for s in SOURCES}}

    v2 = keras.models.load_model(config.dataset_paths("combined")["model_path"])
    y_v2 = predict(v2, test)
    results["v2_combined_model"] = {"overall": scores(y_true, y_v2), "per_source": per_source(y_true, y_v2, sources)}

    v1 = keras.models.load_model(config.MODEL_PATH)
    y_v1 = predict(v1, test)
    fair = sources != "trashnet"   # v1 may have trained on some TrashNet test images
    results["v1_vs_v2_on_non_trashnet_test_images"] = {
        "v1_trashnet_model": {"overall": scores(y_true[fair], y_v1[fair]),
                              "per_source": per_source(y_true, y_v1, np.where(fair, sources, "excluded"))},
        "v2_combined_model": {"overall": scores(y_true[fair], y_v2[fair]),
                              "per_source": per_source(y_true, y_v2, np.where(fair, sources, "excluded"))},
    }

    if not args.skip_scratch:
        results["scratch_cnn_baseline"] = run_scratch(splits)

    (OUT_DIR / "experiments.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
