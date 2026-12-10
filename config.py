"""
Project-wide configuration for the AI-Based Waste Classification System.

Every script (training, evaluation, prediction and the web app) imports its
constants from here, so the class order, image size and file locations can
never drift out of sync between components.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (always resolved from the project root, never from the current
# working directory, so scripts can be run from anywhere)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
SAMPLES_DIR = PROJECT_ROOT / "samples" / "real_world"

MODEL_PATH = MODELS_DIR / "waste_classifier.keras"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"
METRICS_PATH = RESULTS_DIR / "metrics.json"

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
# TrashNet categories in alphabetical order. The index of each name is the
# integer label used by the model, so this order must never change.
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
NUM_CLASSES = len(CLASS_NAMES)

# Which image collection to train and evaluate on (can be overridden with the
# --dataset option of train.py, evaluate.py and benchmark.py):
#   "trashnet"  the original 2,527 TrashNet images (data/dataset-resized/)
#   "combined"  TrashNet + RealWaste + a 12-class garbage dataset, merged,
#               de-duplicated and balanced by src/build_dataset.py (data/combined/)
DATASET = "trashnet"
DATASET_CHOICES = ("trashnet", "combined")

# Largest number of images kept per class when building the combined dataset.
# Classes with fewer images after de-duplication keep all of them.
COMBINED_CLASS_CAP = 1300
# Two images whose perceptual hashes differ in at most this many of their 64
# bits are treated as the same photo (exact or near-duplicate).
DUPLICATE_HASH_DISTANCE = 4
# Longer side, in pixels, of the images written to data/combined/.
COMBINED_IMAGE_LONG_SIDE = 384


def dataset_paths(dataset: str = DATASET) -> dict[str, Path]:
    """
    Return where a dataset's images live and where its outputs are written.

    The TrashNet run keeps the original locations (models/ and results/), so the
    model shipped with the web app is never overwritten by a combined run. The
    combined run writes everything into its own sub-folders.

    Keys: images_dir, models_dir, model_path, class_names_path, results_dir,
    split_stats_path (class counts per train/val/test split) and resources_dir
    (training and inference resource measurements).
    """
    if dataset == "trashnet":
        images_dir, models_dir, results_dir = DATA_DIR / "dataset-resized", MODELS_DIR, RESULTS_DIR
    elif dataset == "combined":
        images_dir = DATA_DIR / "combined"
        models_dir = MODELS_DIR / "combined"
        results_dir = RESULTS_DIR / "combined"
    else:
        raise ValueError(f"Unknown dataset {dataset!r}; choose one of {DATASET_CHOICES}")
    return {
        "images_dir": images_dir,
        "models_dir": models_dir,
        "model_path": models_dir / "waste_classifier.keras",
        "class_names_path": models_dir / "class_names.json",
        "results_dir": results_dir,
        # For the combined run, dataset_stats.json is already taken by the
        # build report of src/build_dataset.py, so the split counts get their own file.
        "split_stats_path": results_dir
        / ("dataset_stats.json" if dataset == "trashnet" else "split_stats.json"),
        "resources_dir": RESULTS_DIR / dataset,
    }


# Stratified 70 / 15 / 15 split (applied to whichever dataset is used).
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

# ---------------------------------------------------------------------------
# Model and training
# ---------------------------------------------------------------------------
IMG_SIZE = 224          # MobileNetV2's native input resolution
BATCH_SIZE = 32
SEED = 42               # fixed seed so the split and results are reproducible

# Two-stage training schedule (defaults for train.py; all can be overridden on
# the command line, e.g. with more epochs when training on a Colab GPU).
STAGE1_EPOCHS = 20              # stage 1: frozen MobileNetV2 base, train new head
STAGE2_EPOCHS = 30              # stage 2: fine-tune the top of the base
STAGE1_LEARNING_RATE = 1e-3
STAGE2_LEARNING_RATE = 1e-5     # much lower, so pre-trained features are not destroyed
FINE_TUNE_LAYERS = 54           # layers unfrozen in stage 2: block 11 upwards of 154
EARLY_STOPPING_PATIENCE = 5     # epochs without val-loss improvement before stopping
