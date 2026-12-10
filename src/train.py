"""
Train the waste classifier in two stages (transfer learning + fine-tuning).

Stage 1  The MobileNetV2 base is frozen and only the new classification head
         is trained, with a relatively high learning rate (Adam, 1e-3).
Stage 2  The top layers of the base are unfrozen and the whole network is
         fine-tuned with a much lower learning rate (Adam, 1e-5) so the
         pre-trained ImageNet features are adjusted, not destroyed.

Both stages use balanced class weights (TrashNet is imbalanced), EarlyStopping
on the validation loss (restoring the best weights) and ReduceLROnPlateau. The
model with the lowest validation loss across both stages is saved to
``models/waste_classifier.keras``.

While training runs, a ResourceMonitor (src/monitor.py) records RAM and CPU
usage every second and the time taken by every epoch.

Outputs for the default TrashNet run (``--dataset trashnet``):
    models/waste_classifier.keras   best model (raw 0-255 RGB in, 6 probabilities out)
    models/class_names.json         class names in the model's output order
    results/history.json            per-epoch metrics of both stages, timings
    results/dataset_stats.json      class counts for each split
    results/trashnet/resources_training.json and .png   RAM / CPU / time measurements

For ``--dataset combined`` the same files go to models/combined/ and
results/combined/ (with the split counts in split_stats.json), so the TrashNet
model used by the web app is never overwritten.

Usage (run from the project root):
    python src/train.py                         full run with the defaults from config.py
    python src/train.py --dataset combined      full run on the larger combined dataset
    python src/train.py --quick                 smoke test: tiny subset, 1 epoch per stage
    python src/train.py --help                  list every option

On Google Colab (Runtime > Change runtime type > GPU) the same script runs on
the GPU automatically, so more epochs are affordable, for example:
    !python src/train.py --stage1-epochs 30 --stage2-epochs 50
Alternatively use notebooks/waste_classifier_colab.ipynb.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Make the project root (which holds config.py) importable when this file is
# run directly as a script, e.g. "python src/train.py".
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow start-up noise

import keras
import numpy as np
import tensorflow as tf

import config
from src import data
from src.model import build_model, compile_model, unfreeze_for_finetuning
from src.monitor import EpochTimer, ResourceMonitor, machine_info

# Size of the --quick smoke-test subset (images per class).
QUICK_TRAIN_PER_CLASS = 8
QUICK_VAL_PER_CLASS = 4


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command-line options (defaults come from config.py)."""
    parser = argparse.ArgumentParser(
        description="Train the MobileNetV2 waste classifier in two stages.",
        epilog="Example for a Colab GPU: python src/train.py "
        "--stage1-epochs 30 --stage2-epochs 50",
    )
    parser.add_argument("--dataset", choices=config.DATASET_CHOICES, default=config.DATASET,
                        help="image collection to train on (default: %(default)s)")
    parser.add_argument("--stage1-epochs", type=int, default=config.STAGE1_EPOCHS,
                        help="maximum epochs with the frozen base (default: %(default)s)")
    parser.add_argument("--stage2-epochs", type=int, default=config.STAGE2_EPOCHS,
                        help="maximum fine-tuning epochs (default: %(default)s)")
    parser.add_argument("--stage1-lr", type=float, default=config.STAGE1_LEARNING_RATE,
                        help="stage 1 learning rate (default: %(default)s)")
    parser.add_argument("--stage2-lr", type=float, default=config.STAGE2_LEARNING_RATE,
                        help="stage 2 learning rate (default: %(default)s)")
    parser.add_argument("--fine-tune-layers", type=int, default=config.FINE_TUNE_LAYERS,
                        help="number of top MobileNetV2 layers to unfreeze in stage 2 "
                             "(default: %(default)s)")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE,
                        help="images per batch (default: %(default)s)")
    parser.add_argument("--patience", type=int, default=config.EARLY_STOPPING_PATIENCE,
                        help="EarlyStopping patience in epochs (default: %(default)s)")
    parser.add_argument("--trained-on", default=None,
                        help='label stored in the results, e.g. "GPU (Colab)" '
                             "(default: detected automatically)")
    parser.add_argument("--quick", action="store_true",
                        help="smoke test: train on a tiny subset for 1 epoch per stage")
    args = parser.parse_args(argv)
    if args.quick:
        args.stage1_epochs = 1
        args.stage2_epochs = 1
    return args


def detect_hardware() -> str:
    """Describe where training runs, e.g. "CPU (local)" or "GPU (Colab)"."""
    device = "GPU" if tf.config.list_physical_devices("GPU") else "CPU"
    in_colab = "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ
    return f"{device} ({'Colab' if in_colab else 'local'})"


def make_callbacks(
    patience: int, model_path: Path, best_val_loss: float | None = None
) -> list:
    """
    Create the callbacks used in each training stage.

    Args:
        patience: Epochs without improvement before EarlyStopping ends the stage.
        model_path: Where the best model is saved.
        best_val_loss: Best validation loss from an earlier stage. The model
            file is only overwritten when this value is beaten, so the saved
            model is the best one across *both* stages.
    """
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.2, patience=2, min_lr=1e-7, verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
            initial_value_threshold=best_val_loss,
        ),
    ]


def print_heading(text: str) -> None:
    """Print a clearly visible section heading in the console log."""
    print(f"\n{'=' * 70}\n{text}\n{'=' * 70}", flush=True)


def to_float_list(values) -> list[float]:
    """Convert a list of numpy numbers into plain floats for JSON."""
    return [float(value) for value in values]


def count_trainable_params(model: keras.Model) -> int:
    """Number of weights that the optimiser is currently allowed to update."""
    return sum(int(np.prod(weight.shape)) for weight in model.trainable_weights)


def save_resource_report(
    monitor: ResourceMonitor, timers: list[EpochTimer], args: argparse.Namespace,
    n_train: int, resources_dir: Path,
) -> Path:
    """Write resources_training.json and resources_training.png for this run."""
    resources_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset": args.dataset,
        "quick_smoke_test": args.quick,
        "n_train_images": n_train,
        "batch_size": args.batch_size,
        "machine": machine_info(),
        **monitor.summary(),
        "epoch_seconds": {timer.stage: timer.epoch_seconds for timer in timers},
        "mean_epoch_seconds": {
            timer.stage: round(sum(timer.epoch_seconds) / len(timer.epoch_seconds), 1)
            for timer in timers if timer.epoch_seconds
        },
        "samples": monitor.samples,
    }
    json_path = resources_dir / "resources_training.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    monitor.plot(resources_dir / "resources_training.png",
                 title=f"Resource usage while training ({args.dataset} dataset, "
                       f"{n_train} training images)")
    return json_path


def main(argv: list[str] | None = None) -> None:
    """Run the full two-stage training procedure."""
    args = parse_args(argv)
    keras.utils.set_random_seed(config.SEED)  # reproducible weights and augmentation
    trained_on = args.trained_on or detect_hardware()
    paths = config.dataset_paths(args.dataset)
    model_path = paths["model_path"]
    history_path = paths["results_dir"] / "history.json"

    # Record RAM and CPU usage for the whole run, including data loading.
    monitor = ResourceMonitor(interval=1.0).start()

    # ------------------------------------------------------------------ data
    print_heading(f"Preparing data ({args.dataset} dataset)")
    splits = data.load_splits(dataset=args.dataset)
    source = data.DATASET_URL if args.dataset == "trashnet" else "data/combined (src/build_dataset.py)"
    data.save_dataset_stats(splits, paths["split_stats_path"], source=source)
    train_split, val_split = splits["train"], splits["val"]
    if args.quick:
        print("QUICK MODE: using a tiny subset and 1 epoch per stage (smoke test only).")
        train_split = data.take_per_class(train_split, QUICK_TRAIN_PER_CLASS)
        val_split = data.take_per_class(val_split, QUICK_VAL_PER_CLASS)

    print(f"Training images:   {len(train_split.paths)}")
    print(f"Validation images: {len(val_split.paths)}")
    print(f"Test images:       {len(splits['test'].paths)} (held out, used by evaluate.py)")

    class_weights = data.compute_class_weights(train_split.labels)
    print("Class weights (balanced):")
    for label, weight in class_weights.items():
        print(f"  {config.CLASS_NAMES[label]:<10} {weight:.3f}")

    train_ds = data.make_dataset(train_split, training=True, batch_size=args.batch_size)
    val_ds = data.make_dataset(val_split, training=False, batch_size=args.batch_size)

    print(f"Hardware: {trained_on} | TensorFlow {tf.__version__} | Keras {keras.__version__}")
    paths["models_dir"].mkdir(parents=True, exist_ok=True)
    paths["results_dir"].mkdir(parents=True, exist_ok=True)

    # --------------------------------------------- stage 1: train the head
    print_heading(f"Stage 1: frozen MobileNetV2 base, Adam lr={args.stage1_lr:g}, "
                  f"up to {args.stage1_epochs} epochs")
    model = build_model()
    compile_model(model, args.stage1_lr)
    print(f"Trainable parameters: {count_trainable_params(model):,}")

    stage1_timer = EpochTimer("stage1")
    start = time.perf_counter()
    stage1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.stage1_epochs,
        shuffle=False,  # the tf.data pipeline already reshuffles every epoch
        class_weight=class_weights,
        callbacks=make_callbacks(args.patience, model_path) + [stage1_timer],
        verbose=2,
    )
    stage1_minutes = (time.perf_counter() - start) / 60
    stage1_epochs_run = len(stage1.history["loss"])
    stage1_best_val_loss = min(stage1.history["val_loss"])
    print(f"Stage 1 finished: {stage1_epochs_run} epochs in {stage1_minutes:.1f} min, "
          f"best val_loss {stage1_best_val_loss:.4f}")

    # ------------------------------------------ stage 2: fine-tune the base
    print_heading(f"Stage 2: fine-tuning top {args.fine_tune_layers} base layers, "
                  f"Adam lr={args.stage2_lr:g}, up to {args.stage2_epochs} epochs")
    monitor.mark("stage 2 (fine-tuning) starts")
    n_unfrozen = unfreeze_for_finetuning(model, args.fine_tune_layers)
    compile_model(model, args.stage2_lr)  # recompile so the new trainable flags apply
    print(f"Unfrozen base layers (BatchNorm kept frozen): {n_unfrozen}")
    print(f"Trainable parameters: {count_trainable_params(model):,}")

    stage2_timer = EpochTimer("stage2")
    start = time.perf_counter()
    stage2 = model.fit(
        train_ds,
        validation_data=val_ds,
        # Continue the epoch numbering from stage 1 so the log reads naturally.
        initial_epoch=stage1_epochs_run,
        epochs=stage1_epochs_run + args.stage2_epochs,
        shuffle=False,
        class_weight=class_weights,
        callbacks=make_callbacks(args.patience, model_path, best_val_loss=stage1_best_val_loss)
        + [stage2_timer],
        verbose=2,
    )
    stage2_minutes = (time.perf_counter() - start) / 60
    stage2_epochs_run = len(stage2.history["loss"])
    print(f"Stage 2 finished: {stage2_epochs_run} epochs in {stage2_minutes:.1f} min, "
          f"best val_loss {min(stage2.history['val_loss']):.4f}")

    # ------------------------------------------------------- save outputs
    paths["class_names_path"].write_text(json.dumps(config.CLASS_NAMES, indent=2), encoding="utf-8")

    combined = {
        key: to_float_list(stage1.history[key]) + to_float_list(stage2.history[key])
        for key in ("accuracy", "val_accuracy", "loss", "val_loss", "learning_rate")
    }
    best_index = int(np.argmin(combined["val_loss"]))  # epoch of the saved model
    history = {
        "dataset": args.dataset,
        "stage1_epochs": stage1_epochs_run,
        "stage2_epochs": stage2_epochs_run,
        # Index (0-based) of the first stage 2 epoch in the combined lists below.
        "fine_tune_start_epoch": stage1_epochs_run,
        "best_epoch": best_index + 1,
        "best_val_loss": combined["val_loss"][best_index],
        "best_val_accuracy": combined["val_accuracy"][best_index],
        "stage1_time_minutes": round(stage1_minutes, 2),
        "stage2_time_minutes": round(stage2_minutes, 2),
        "train_time_minutes": round(stage1_minutes + stage2_minutes, 2),
        "trained_on": trained_on,
        "tensorflow_version": tf.__version__,
        "n_train": len(train_split.paths),
        "n_val": len(val_split.paths),
        "settings": {
            "quick": args.quick,
            "max_stage1_epochs": args.stage1_epochs,
            "max_stage2_epochs": args.stage2_epochs,
            "stage1_learning_rate": args.stage1_lr,
            "stage2_learning_rate": args.stage2_lr,
            "fine_tune_layers": args.fine_tune_layers,
            "batch_size": args.batch_size,
            "early_stopping_patience": args.patience,
            "seed": config.SEED,
        },
        "history": combined,
    }
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    monitor.stop()
    resources_path = save_resource_report(monitor, [stage1_timer, stage2_timer], args,
                                          len(train_split.paths), paths["resources_dir"])
    usage = monitor.summary()

    print_heading("Training complete")
    print(f"Total training time: {history['train_time_minutes']:.1f} min on {trained_on}")
    print(f"Saved model is from epoch {history['best_epoch']}: "
          f"val_loss {history['best_val_loss']:.4f}, "
          f"val_accuracy {history['best_val_accuracy']:.2%}")
    print(f"Peak RAM {usage['process_ram_mb']['peak'] / 1024:.2f} GB, "
          f"mean CPU {usage['process_cpu_percent_of_machine']['mean']:.0f}% of the machine")
    print(f"Model saved to:       {model_path}")
    print(f"Class names saved to: {paths['class_names_path']}")
    print(f"History saved to:     {history_path}")
    print(f"Resources saved to:   {resources_path}")
    print(f"Next step: python src/evaluate.py --dataset {args.dataset}")


if __name__ == "__main__":
    main()
