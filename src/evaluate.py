"""
Evaluate the trained waste classifier on the held-out test set.

The test set is recreated with the same seeded, stratified split used during
training, so none of these images were seen while training or choosing the
best epoch. The script reports overall accuracy and loss, per-class precision,
recall and F1-score, and a confusion matrix (all via scikit-learn).

Outputs (in results/ for TrashNet, results/combined/ for --dataset combined):
    metrics.json                   headline numbers used by the README and web app
    classification_report.txt      scikit-learn's per-class report
    confusion_matrix.png           counts and row-normalised (recall) matrices
    training_curves.png            accuracy and loss for both training stages
    misclassified_examples.png     the model's most confident mistakes

Usage (run from the project root, after src/train.py):
    python src/evaluate.py
    python src/evaluate.py --dataset combined
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Make the project root (which holds config.py) importable when this file is
# run directly as a script, e.g. "python src/evaluate.py".
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow start-up noise

import keras
import matplotlib

matplotlib.use("Agg")  # draw straight to files; no window is needed
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
import tensorflow as tf
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

import config
from src import data

# Output file names; they are written to the results folder of the chosen dataset.
HISTORY_FILE = "history.json"
REPORT_FILE = "classification_report.txt"
CONFUSION_MATRIX_FILE = "confusion_matrix.png"
CURVES_FILE = "training_curves.png"
MISCLASSIFIED_FILE = "misclassified_examples.png"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description="Evaluate the waste classifier on the test set.")
    parser.add_argument("--dataset", choices=config.DATASET_CHOICES, default=config.DATASET,
                        help="which dataset's test set and model to use (default: %(default)s)")
    parser.add_argument("--model", type=Path, default=None,
                        help="path to the saved .keras model "
                             "(default: the model trained on the chosen dataset)")
    parser.add_argument("--examples", type=int, default=12,
                        help="number of misclassified test images to show (default: %(default)s)")
    return parser.parse_args(argv)


def load_training_history(history_path: Path) -> dict:
    """Load the history.json written by train.py (empty dict if it is missing)."""
    if not history_path.exists():
        print(f"Warning: {history_path} not found; training details will be left empty.")
        return {}
    return json.loads(history_path.read_text(encoding="utf-8"))


def cross_entropy(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    """Mean categorical cross-entropy, the same loss that was minimised in training."""
    true_class_probability = probabilities[np.arange(len(y_true)), y_true]
    return float(-np.mean(np.log(np.clip(true_class_probability, 1e-7, 1.0))))


def compute_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict:
    """Calculate accuracy, loss, F1-scores, per-class metrics and the confusion matrix."""
    y_pred = probabilities.argmax(axis=1)
    labels = list(range(config.NUM_CLASSES))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return {
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "test_loss": cross_entropy(y_true, probabilities),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(config.CLASS_NAMES)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_confusion_matrix(matrix: np.ndarray, accuracy: float, path: Path) -> None:
    """Draw the confusion matrix as raw counts and as row percentages side by side."""
    row_totals = matrix.sum(axis=1, keepdims=True)
    normalised = np.divide(matrix, row_totals, out=np.zeros(matrix.shape),
                           where=row_totals > 0)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    panels = [
        (axes[0], matrix, "Counts", lambda v: f"{int(v)}"),
        (axes[1], normalised, "Row-normalised (recall per class)", lambda v: f"{v:.0%}"),
    ]
    for ax, values, title, fmt in panels:
        image = ax.imshow(values, cmap="Blues")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(title)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_xticks(range(config.NUM_CLASSES), config.CLASS_NAMES, rotation=45, ha="right")
        ax.set_yticks(range(config.NUM_CLASSES), config.CLASS_NAMES)
        threshold = values.max() / 2
        for row in range(config.NUM_CLASSES):
            for col in range(config.NUM_CLASSES):
                colour = "white" if values[row, col] > threshold else "black"
                ax.text(col, row, fmt(values[row, col]), ha="center", va="center", color=colour)
    fig.suptitle(f"Confusion matrix on the held-out test set (accuracy {accuracy:.1%})",
                 fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(history: dict, path: Path) -> None:
    """Plot training/validation accuracy and loss with a marker where fine-tuning starts."""
    curves = history["history"]
    epochs = np.arange(1, len(curves["loss"]) + 1)
    fine_tune_start = history["fine_tune_start_epoch"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metric, title in [(axes[0], "accuracy", "Accuracy"), (axes[1], "loss", "Loss")]:
        ax.plot(epochs, curves[metric], marker="o", markersize=3, label=f"Training {metric}")
        ax.plot(epochs, curves[f"val_{metric}"], marker="o", markersize=3,
                label=f"Validation {metric}")
        # Stage 2 begins after the last stage 1 epoch.
        ax.axvline(fine_tune_start + 0.5, color="grey", linestyle="--",
                   label="Fine-tuning starts")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))  # whole epochs only
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Training curves: stage 1 (frozen base) and stage 2 (fine-tuning)", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_misclassified(
    paths: list[str],
    y_true: np.ndarray,
    probabilities: np.ndarray,
    path: Path,
    max_examples: int,
) -> int:
    """
    Show the misclassified test images the model was most confident about.

    Returns:
        The total number of misclassified test images.
    """
    y_pred = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    wrong = np.flatnonzero(y_pred != y_true)
    # Most confident mistakes first: these are the most informative to discuss.
    shown = wrong[np.argsort(-confidence[wrong])][:max_examples]

    n_cols = 4
    n_rows = max(1, int(np.ceil(len(shown) / n_cols)))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.3 * n_rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, index in zip(axes.flat, shown):
        with Image.open(paths[index]) as image:
            ax.imshow(image.convert("RGB"))
        ax.set_title(
            f"True: {config.CLASS_NAMES[y_true[index]]}\n"
            f"Predicted: {config.CLASS_NAMES[y_pred[index]]} ({confidence[index]:.0%})",
            fontsize=10,
        )
    if len(shown) == 0:
        axes[0, 0].text(0.5, 0.5, "No misclassified test images", ha="center", va="center")
    fig.suptitle(f"Misclassified test images ({len(wrong)} in total, most confident shown)",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return len(wrong)


def main(argv: list[str] | None = None) -> None:
    """Evaluate the saved model and write all result files."""
    args = parse_args(argv)
    paths = config.dataset_paths(args.dataset)
    results_dir = paths["results_dir"]
    if args.model is None:
        args.model = paths["model_path"]
    if not args.model.exists():
        sys.exit(f"Model not found at {args.model}. "
                 f"Train it first: python src/train.py --dataset {args.dataset}")

    print(f"Loading model from {args.model}")
    model = keras.models.load_model(args.model)
    if model.output_shape[-1] != config.NUM_CLASSES:
        sys.exit(f"Model outputs {model.output_shape[-1]} classes, expected {config.NUM_CLASSES}.")

    splits = data.load_splits(dataset=args.dataset)  # same seed -> exactly the same test images as in training
    test_split = splits["test"]
    print(f"Evaluating on {len(test_split.paths)} held-out test images...")
    test_ds = data.make_dataset(test_split, training=False)
    probabilities = model.predict(test_ds, verbose=0)
    y_true = test_split.labels

    history = load_training_history(results_dir / HISTORY_FILE)
    metrics = compute_metrics(y_true, probabilities)
    metrics.update({
        "dataset": args.dataset,
        "n_train": history.get("n_train", len(splits["train"].paths)),
        "n_val": history.get("n_val", len(splits["val"].paths)),
        "n_test": len(test_split.paths),
        "stage1_epochs": history.get("stage1_epochs"),
        "stage2_epochs": history.get("stage2_epochs"),
        "train_time_minutes": history.get("train_time_minutes"),
        "tensorflow_version": history.get("tensorflow_version", tf.__version__),
        "trained_on": history.get("trained_on"),
    })

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / config.METRICS_PATH.name).write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    report = classification_report(
        y_true, probabilities.argmax(axis=1), labels=list(range(config.NUM_CLASSES)),
        target_names=config.CLASS_NAMES, digits=4, zero_division=0,
    )
    (results_dir / REPORT_FILE).write_text(
        f"Classification report - held-out test set ({len(y_true)} images)\n\n{report}",
        encoding="utf-8",
    )

    plot_confusion_matrix(np.array(metrics["confusion_matrix"]), metrics["test_accuracy"],
                          results_dir / CONFUSION_MATRIX_FILE)
    if history:
        plot_training_curves(history, results_dir / CURVES_FILE)
    n_wrong = plot_misclassified(test_split.paths, y_true, probabilities,
                                 results_dir / MISCLASSIFIED_FILE, args.examples)

    print(f"\n{report}")
    print(f"Test accuracy: {metrics['test_accuracy']:.2%}   Test loss: {metrics['test_loss']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}   Weighted F1: {metrics['weighted_f1']:.4f}")
    print(f"Misclassified test images: {n_wrong} of {len(y_true)}")
    print(f"\nResults written to {results_dir}")


if __name__ == "__main__":
    main()
