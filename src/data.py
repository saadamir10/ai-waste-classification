"""
Data handling for the waste classifier.

This module is responsible for everything that happens to the TrashNet images
before they reach the model:

1. Downloading and extracting the resized TrashNet dataset (512x384 images).
2. Listing the image files and giving each one an integer label.
3. Making a reproducible, stratified 70 / 15 / 15 train / validation / test split.
4. Writing summary statistics about the split to ``results/dataset_stats.json``.
5. Building efficient ``tf.data`` pipelines that decode, resize, batch and
   prefetch the images.
6. Calculating class weights to counter the class imbalance in TrashNet.

Images leave the pipeline as RAW RGB pixels (float32, values 0-255). Scaling to
the range MobileNetV2 expects happens inside the model itself, so the web app
and the prediction script never have to remember to do it.

The same functions also work for the larger "combined" dataset built by
``src/build_dataset.py``; pass ``dataset="combined"`` to ``load_splits``.

Run this file directly to download the dataset and print the split summary:
    python src/data.py
    python src/data.py --dataset combined
"""

import argparse
import json
import os
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import NamedTuple

# Make the project root (which holds config.py) importable when this file is
# run directly as a script, e.g. "python src/data.py".
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow start-up noise

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

import config

# Resized TrashNet (Thung & Yang, 2016), served from the authors' GitHub repository.
DATASET_URL = (
    "https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip"
)
ZIP_PATH = config.DATA_DIR / "dataset-resized.zip"
IMAGES_DIR = config.DATA_DIR / "dataset-resized"
DATASET_STATS_PATH = config.RESULTS_DIR / "dataset_stats.json"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


class Split(NamedTuple):
    """One subset of the dataset: image file paths and their integer labels."""

    paths: list[str]
    labels: np.ndarray


# ---------------------------------------------------------------------------
# Download and extraction
# ---------------------------------------------------------------------------
def is_dataset_extracted(images_dir: Path = IMAGES_DIR) -> bool:
    """Return True if every class folder exists and contains at least one image."""
    for class_name in config.CLASS_NAMES:
        class_dir = images_dir / class_name
        if not class_dir.is_dir() or not any(class_dir.iterdir()):
            return False
    return True


def _print_download_progress(blocks: int, block_size: int, total_size: int) -> None:
    """Progress callback for ``urllib.request.urlretrieve``."""
    if total_size > 0:
        percent = min(100.0, blocks * block_size * 100 / total_size)
        print(f"\r  Downloading... {percent:5.1f}%", end="", flush=True)


def _is_junk_file(member_name: str) -> bool:
    """Return True for macOS metadata entries that are not real images."""
    parts = member_name.split("/")
    return "__MACOSX" in parts or parts[-1].startswith(".")


def download_dataset() -> Path:
    """
    Make sure the resized TrashNet images are available locally.

    The download (about 43 MB) and the extraction are both skipped if they have
    already been done, so this is cheap to call at the start of every script.

    Returns:
        Path to the folder that contains one sub-folder per class.
    """
    if is_dataset_extracted():
        return IMAGES_DIR

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not ZIP_PATH.exists():
        print(f"Downloading TrashNet (resized) from {DATASET_URL}")
        partial_path = ZIP_PATH.with_suffix(".part")
        urllib.request.urlretrieve(DATASET_URL, partial_path, _print_download_progress)
        print()
        partial_path.replace(ZIP_PATH)  # only rename once the download is complete

    print(f"Extracting {ZIP_PATH.name} into {config.DATA_DIR}")
    with zipfile.ZipFile(ZIP_PATH) as archive:
        for member in archive.infolist():
            # Skip folders and the macOS metadata files (__MACOSX, .DS_Store).
            if member.is_dir() or _is_junk_file(member.filename):
                continue
            # ZipFile.extract strips absolute paths and ".." for safety.
            archive.extract(member, config.DATA_DIR)

    if not is_dataset_extracted():
        raise RuntimeError(f"Extraction failed: class folders missing in {IMAGES_DIR}")
    return IMAGES_DIR


# ---------------------------------------------------------------------------
# Listing files and splitting
# ---------------------------------------------------------------------------
def list_image_files(images_dir: Path = IMAGES_DIR) -> tuple[list[str], np.ndarray]:
    """
    List every image in ``images_dir`` together with its integer label.

    The label is the position of the class folder's name in
    ``config.CLASS_NAMES``. Files are sorted by name inside each class so the
    list (and therefore the random split) is identical on every computer.

    Returns:
        A tuple ``(paths, labels)``.
    """
    paths: list[str] = []
    labels: list[int] = []
    for label, class_name in enumerate(config.CLASS_NAMES):
        class_dir = Path(images_dir) / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")
        for file_path in sorted(class_dir.iterdir(), key=lambda p: p.name):
            if file_path.suffix.lower() in IMAGE_EXTENSIONS and not file_path.name.startswith("."):
                paths.append(str(file_path))
                labels.append(label)
    return paths, np.array(labels, dtype=np.int64)


def split_dataset(
    paths: list[str], labels: np.ndarray, seed: int = config.SEED
) -> dict[str, Split]:
    """
    Split the data into stratified train / validation / test subsets (70/15/15).

    "Stratified" means each subset keeps the same class proportions as the
    full dataset, which matters because TrashNet is imbalanced. The split is
    done in two steps: first the 30% hold-out is separated from the training
    data, then that hold-out is divided equally into validation and test sets.

    Args:
        paths: Image file paths.
        labels: Integer label for each path.
        seed: Random seed, so the same split is produced every time.

    Returns:
        A dictionary with the keys ``"train"``, ``"val"`` and ``"test"``.
    """
    holdout_fraction = config.VAL_FRACTION + config.TEST_FRACTION
    train_paths, holdout_paths, train_labels, holdout_labels = train_test_split(
        paths, labels, test_size=holdout_fraction, stratify=labels, random_state=seed
    )
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        holdout_paths,
        holdout_labels,
        test_size=config.TEST_FRACTION / holdout_fraction,
        stratify=holdout_labels,
        random_state=seed,
    )
    return {
        "train": Split(list(train_paths), np.asarray(train_labels)),
        "val": Split(list(val_paths), np.asarray(val_labels)),
        "test": Split(list(test_paths), np.asarray(test_labels)),
    }


def get_images_dir(dataset: str = config.DATASET) -> Path:
    """
    Return the folder of class sub-folders for ``dataset``.

    TrashNet is downloaded automatically. The combined dataset has to be built
    once with ``python src/build_dataset.py`` (it needs about 1 GB of downloads).
    """
    if dataset == "trashnet":
        return download_dataset()
    images_dir = config.dataset_paths(dataset)["images_dir"]
    if not is_dataset_extracted(images_dir):
        raise FileNotFoundError(
            f"The {dataset} dataset was not found in {images_dir}. "
            "Build it first with: python src/build_dataset.py"
        )
    return images_dir


def load_splits(seed: int = config.SEED, dataset: str = config.DATASET) -> dict[str, Split]:
    """Make sure the dataset is available and return the seeded stratified split."""
    paths, labels = list_image_files(get_images_dir(dataset))
    return split_dataset(paths, labels, seed=seed)


def take_per_class(split: Split, n_per_class: int) -> Split:
    """
    Return a small subset with at most ``n_per_class`` images of each class.

    Used by the ``--quick`` smoke-test mode of the training script.
    """
    keep = []
    for label in range(config.NUM_CLASSES):
        keep.extend(np.flatnonzero(split.labels == label)[:n_per_class])
    keep.sort()
    return Split([split.paths[i] for i in keep], split.labels[keep])


def class_counts(labels: np.ndarray) -> dict[str, int]:
    """Count how many images of each class appear in ``labels``."""
    counts = np.bincount(labels, minlength=config.NUM_CLASSES)
    return {name: int(count) for name, count in zip(config.CLASS_NAMES, counts)}


def save_dataset_stats(
    splits: dict[str, Split], path: Path = DATASET_STATS_PATH, source: str = DATASET_URL
) -> dict:
    """
    Write per-class image counts for each split (and overall percentages) to JSON.

    Returns:
        The statistics dictionary that was written.
    """
    all_labels = np.concatenate([split.labels for split in splits.values()])
    total = len(all_labels)
    overall = class_counts(all_labels)

    stats = {
        "source": source,
        "seed": config.SEED,
        "split_fractions": {
            "train": config.TRAIN_FRACTION,
            "val": config.VAL_FRACTION,
            "test": config.TEST_FRACTION,
        },
        "total_images": total,
        "class_counts": overall,
        "class_percentages": {
            name: round(100 * count / total, 2) for name, count in overall.items()
        },
        "splits": {
            name: {"total": len(split.labels), "per_class": class_counts(split.labels)}
            for name, split in splits.items()
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def compute_class_weights(labels: np.ndarray) -> dict[int, float]:
    """
    Calculate "balanced" class weights with scikit-learn.

    Each weight is ``n_samples / (n_classes * n_samples_in_class)``, so rare
    classes such as *trash* count for more in the loss and common classes such
    as *paper* count for less.
    """
    classes = np.arange(config.NUM_CLASSES)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=labels)
    return {int(label): float(weight) for label, weight in zip(classes, weights)}


# ---------------------------------------------------------------------------
# tf.data pipelines
# ---------------------------------------------------------------------------
def _load_and_resize(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """Read one image file, decode it to RGB and resize it to IMG_SIZE x IMG_SIZE."""
    image_bytes = tf.io.read_file(path)
    image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    image = tf.image.resize(
        image, (config.IMG_SIZE, config.IMG_SIZE), method="bilinear", antialias=True
    )
    # Stored as uint8 so the in-memory cache uses a quarter of the RAM of float32.
    image = tf.saturate_cast(tf.round(image), tf.uint8)
    return image, label


def _to_float(images: tf.Tensor, labels: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """Convert a batch of uint8 images to float32 in the range 0-255."""
    return tf.cast(images, tf.float32), labels


def make_dataset(
    split: Split,
    training: bool,
    batch_size: int = config.BATCH_SIZE,
    seed: int = config.SEED,
) -> tf.data.Dataset:
    """
    Build a ``tf.data`` pipeline for one split.

    Decoded and resized images are cached in memory after the first epoch, so
    the JPEG files are only read from disk once. Training data is reshuffled
    every epoch; validation and test data keep a fixed order so predictions
    can be matched back to file names.

    Returns:
        A dataset of ``(images, labels)`` batches, where images are float32
        tensors of shape (batch, IMG_SIZE, IMG_SIZE, 3) with values 0-255.
    """
    dataset = tf.data.Dataset.from_tensor_slices((split.paths, split.labels))
    dataset = dataset.map(_load_and_resize, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.cache()
    if training:
        dataset = dataset.shuffle(len(split.paths), seed=seed, reshuffle_each_iteration=True)
    dataset = dataset.batch(batch_size)
    dataset = dataset.map(_to_float, num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.prefetch(tf.data.AUTOTUNE)


def main(argv: list[str] | None = None) -> None:
    """Download the data, make the split and print a short summary."""
    parser = argparse.ArgumentParser(description="Prepare the data split and print a summary.")
    parser.add_argument("--dataset", choices=config.DATASET_CHOICES, default=config.DATASET,
                        help="which image collection to use (default: %(default)s)")
    args = parser.parse_args(argv)

    splits = load_splits(dataset=args.dataset)
    stats_path = config.dataset_paths(args.dataset)["split_stats_path"]
    source = DATASET_URL if args.dataset == "trashnet" else "data/combined (src/build_dataset.py)"
    stats = save_dataset_stats(splits, stats_path, source=source)
    print(f"Total images: {stats['total_images']}")
    header = f"{'class':<10}{'train':>8}{'val':>8}{'test':>8}{'total':>8}{'share':>9}"
    print(header)
    print("-" * len(header))
    for name in config.CLASS_NAMES:
        row = [stats["splits"][s]["per_class"][name] for s in ("train", "val", "test")]
        print(
            f"{name:<10}{row[0]:>8}{row[1]:>8}{row[2]:>8}"
            f"{stats['class_counts'][name]:>8}{stats['class_percentages'][name]:>8.1f}%"
        )
    print(f"Statistics written to {stats_path}")


if __name__ == "__main__":
    main()
