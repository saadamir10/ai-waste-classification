"""
Classify your own photos with the trained model (the "real-world images" check).

TrashNet photos all have plain white backgrounds, so a high test accuracy does
not guarantee the model works on everyday photos. This script runs the model
on any image or folder of images and prints the three most likely classes.

If the photos are sorted into sub-folders named after the true class, e.g.
``samples/real_world/plastic/bottle.jpg``, the script also reports how many
were classified correctly.

Usage (run from the project root):
    python src/predict.py                          every image in samples/real_world/
    python src/predict.py path/to/photo.jpg        a single image
    python src/predict.py path/to/folder --csv results/real_world_predictions.csv
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

# Make the project root (which holds config.py) importable when this file is
# run directly as a script, e.g. "python src/predict.py".
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow start-up noise

import keras
import numpy as np
from PIL import Image, ImageOps

import config

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description="Predict the waste class of your own photos.")
    parser.add_argument("path", nargs="?", type=Path, default=config.SAMPLES_DIR,
                        help="an image file or a folder of images (default: %(default)s)")
    parser.add_argument("--model", type=Path, default=config.MODEL_PATH,
                        help="path to the saved .keras model (default: %(default)s)")
    parser.add_argument("--top-k", type=int, default=3,
                        help="number of most likely classes to show (default: %(default)s)")
    parser.add_argument("--csv", type=Path, default=None,
                        help="optional CSV file to save the predictions to")
    return parser.parse_args(argv)


def load_image(path: Path) -> np.ndarray:
    """
    Load an image in the format the model expects.

    The photo is rotated according to its EXIF data (phones often store
    portrait photos sideways), converted to RGB and resized to
    IMG_SIZE x IMG_SIZE. Pixel values stay in the 0-255 range because the
    model does its own scaling.
    """
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image = image.resize((config.IMG_SIZE, config.IMG_SIZE), Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.float32)


def find_images(path: Path) -> list[Path]:
    """Return the image itself, or every image file inside a folder (recursively)."""
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*")
                  if p.suffix.lower() in IMAGE_EXTENSIONS and not p.name.startswith("."))


def true_label_from_folder(image_path: Path, class_names: list[str]) -> str | None:
    """Use the parent folder name as the true class if it is one of the class names."""
    folder = image_path.parent.name.lower()
    return folder if folder in class_names else None


def main(argv: list[str] | None = None) -> None:
    """Predict every requested image and print (and optionally save) the results."""
    args = parse_args(argv)
    if not args.model.exists():
        sys.exit(f"Model not found at {args.model}. Train it first: python src/train.py")
    if not args.path.exists():
        sys.exit(f"Path not found: {args.path}")

    image_paths = find_images(args.path)
    if not image_paths:
        print(f"No images found in {args.path}.")
        print("Add .jpg or .png photos there (see samples/real_world/README.md) and run again.")
        return

    class_names = json.loads(config.CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    model = keras.models.load_model(args.model)
    top_k = min(args.top_k, len(class_names))

    images = np.stack([load_image(path) for path in image_paths])
    probabilities = model.predict(images, batch_size=config.BATCH_SIZE, verbose=0)

    rows = []
    n_labelled = n_correct = 0
    for path, probs in zip(image_paths, probabilities):
        ranking = np.argsort(probs)[::-1][:top_k]
        predicted = class_names[ranking[0]]
        true_label = true_label_from_folder(path, class_names)

        verdict = ""
        if true_label is not None:
            n_labelled += 1
            n_correct += int(predicted == true_label)
            verdict = "  correct" if predicted == true_label else f"  WRONG (true: {true_label})"
        print(f"\n{path.name}{verdict}")
        for rank, index in enumerate(ranking, start=1):
            print(f"  {rank}. {class_names[index]:<10} {probs[index]:7.1%}")

        rows.append({
            "file": str(path),
            "true_label": true_label or "",
            "predicted": predicted,
            "confidence": f"{probs[ranking[0]]:.4f}",
            "top_k": "; ".join(f"{class_names[i]} {probs[i]:.1%}" for i in ranking),
        })

    print(f"\nClassified {len(image_paths)} image(s).")
    if n_labelled:
        print(f"Real-world accuracy on {n_labelled} labelled image(s): "
              f"{n_correct / n_labelled:.1%} ({n_correct} correct)")

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Predictions saved to {args.csv}")


if __name__ == "__main__":
    main()
