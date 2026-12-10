"""
Measure how fast and how heavy the trained model is when it is used.

The script answers the practical questions an examiner is likely to ask:

  - How big is the model file, and how many parameters does it have
    (in total, trained in stage 1, and trained after unfreezing in stage 2)?
  - How long does the model take to load, and how much RAM does it need?
  - How long does it take to classify ONE photo (the web-app case)?
    Reported as mean, median and 95th percentile over many runs.
  - How many photos per second can it classify in batches of 32?
  - How much CPU and RAM is used while it is predicting?

A ResourceMonitor (src/monitor.py) samples RAM and CPU in the background for
the whole benchmark. Real test-set photos are used as input.

Outputs (in results/<dataset>/, e.g. results/trashnet/):
    resources_inference.json    every measurement
    resources_summary.md        the same numbers in plain English, including the
                                training measurements if train.py recorded them

Usage (run from the project root):
    python src/benchmark.py                        the TrashNet model in models/
    python src/benchmark.py --dataset combined     the model in models/combined/
    python src/benchmark.py --runs 300             more timing runs
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Make the project root (which holds config.py) importable when this file is
# run directly as a script, e.g. "python src/benchmark.py".
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow start-up noise

import keras
import numpy as np
import psutil

import config
from src import data
from src.model import build_model, unfreeze_for_finetuning
from src.monitor import BYTES_PER_MB, ResourceMonitor, machine_info
from src.predict import load_image

WARM_UP_RUNS = 10  # the first calls are slow while TensorFlow prepares the graph
THROUGHPUT_BATCH_SIZE = 32
THROUGHPUT_RUNS = 20


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description="Benchmark the speed and memory use of a model.")
    parser.add_argument("--dataset", choices=config.DATASET_CHOICES, default=config.DATASET,
                        help="which run to benchmark (default: %(default)s)")
    parser.add_argument("--model", type=Path, default=None,
                        help="path to a .keras model (default: the model of the chosen dataset)")
    parser.add_argument("--runs", type=int, default=200,
                        help="timed single-image predictions, at least 100 (default: %(default)s)")
    args = parser.parse_args(argv)
    args.runs = max(100, args.runs)
    return args


def process_ram_mb() -> float:
    """RAM currently used by this Python process, in MB."""
    return psutil.Process(os.getpid()).memory_info().rss / BYTES_PER_MB


def count_parameters(fine_tune_layers: int = config.FINE_TUNE_LAYERS) -> dict:
    """
    Count the parameters of a freshly built model in both training stages.

    The weights do not matter for counting, so the base is built without
    downloading the ImageNet weights.
    """
    model = build_model(base_weights=None)

    def trainable(m: keras.Model) -> int:
        return sum(int(np.prod(w.shape)) for w in m.trainable_weights)

    total = model.count_params()
    stage1 = trainable(model)
    unfreeze_for_finetuning(model, fine_tune_layers)
    stage2 = trainable(model)
    return {
        "total": int(total),
        "trainable_stage1_head_only": int(stage1),
        "trainable_stage2_after_unfreezing": int(stage2),
        "fine_tune_layers": fine_tune_layers,
    }


def load_test_images(dataset: str, n_images: int) -> tuple[np.ndarray, float]:
    """
    Load ``n_images`` real test-set photos, preprocessed exactly like the web app.

    Returns:
        The images as one array, and the mean time (ms) to read and resize one photo.
    """
    test_paths = data.load_splits(dataset=dataset)["test"].paths[:n_images]
    images, seconds = [], []
    for path in test_paths:
        start = time.perf_counter()
        images.append(load_image(Path(path)))
        seconds.append(time.perf_counter() - start)
    return np.stack(images), 1000 * float(np.mean(seconds))


def time_single_image(model: keras.Model, images: np.ndarray, runs: int) -> list[float]:
    """Time ``runs`` predictions of one image each (batch size 1), in milliseconds."""
    for i in range(WARM_UP_RUNS):
        model.predict_on_batch(images[i % len(images)][None])
    timings = []
    for i in range(runs):
        batch = images[i % len(images)][None]  # shape (1, 224, 224, 3)
        start = time.perf_counter()
        model.predict_on_batch(batch)
        timings.append(1000 * (time.perf_counter() - start))
    return timings


def time_batches(model: keras.Model, images: np.ndarray) -> dict:
    """Measure throughput (images per second) with batches of 32 images."""
    batch = images[:THROUGHPUT_BATCH_SIZE]
    for _ in range(2):  # warm-up for the new batch shape
        model.predict_on_batch(batch)
    start = time.perf_counter()
    for _ in range(THROUGHPUT_RUNS):
        model.predict_on_batch(batch)
    seconds = time.perf_counter() - start
    n_images = THROUGHPUT_RUNS * len(batch)
    return {
        "batch_size": len(batch),
        "images_processed": n_images,
        "images_per_second": round(n_images / seconds, 1),
        "ms_per_image": round(1000 * seconds / n_images, 2),
    }


def phase_stats(monitor: ResourceMonitor, start_s: float) -> dict:
    """Peak and mean RAM / CPU over the samples taken after ``start_s`` seconds."""
    samples = [s for s in monitor.samples if s["time_s"] >= start_s] or monitor.samples
    result = {}
    for key in ("process_ram_mb", "process_cpu_percent_of_machine", "process_cpu_cores_used",
                "system_cpu_percent"):
        values = [s[key] for s in samples]
        result[key] = {"mean": round(float(np.mean(values)), 2),
                       "peak": round(float(np.max(values)), 2)}
    return result


def write_summary(report: dict, training: dict | None, history: dict | None, path: Path) -> None:
    """Write the measurements as short plain-English sentences for the report and viva."""
    m = report["machine"]
    p = report["parameters"]
    lat = report["single_image_latency_ms"]
    thr = report["batch_throughput"]
    inf = report["during_inference"]
    load = report["model_loading"]
    lines = [
        f"# Resource usage of the {report['dataset']} model",
        "",
        f"All numbers were measured on this computer: {m['cpu_model']} "
        f"({m['physical_cores']} cores, "
        f"{m['logical_cores']} threads) with {m['total_ram_gb']} GB of RAM, "
        f"{'with' if m['gpu_used'] else 'without'} a graphics card (GPU), running "
        f"{m['os'].split(' (')[0]}, Python {m['python_version']} and TensorFlow "
        f"{m['tensorflow_version']}.",
        "",
        "## The model",
        "",
        f"- The saved model file is **{report['model_file_mb']:.1f} MB**.",
        f"- It has **{p['total']:,} parameters** (about {p['total'] / 1e6:.1f} million) in total.",
        f"- In stage 1 of training only the new classification head is trained: "
        f"**{p['trainable_stage1_head_only']:,}** parameters "
        f"({100 * p['trainable_stage1_head_only'] / p['total']:.1f}% of the model).",
        f"- In stage 2 the top {p['fine_tune_layers']} layers of MobileNetV2 are unfrozen, so "
        f"**{p['trainable_stage2_after_unfreezing']:,}** parameters are trained "
        f"({100 * p['trainable_stage2_after_unfreezing'] / p['total']:.1f}% of the model).",
        "",
        "## Using the model (classifying photos)",
        "",
        f"- Loading the model takes **{load['seconds']:.1f} seconds** and adds about "
        f"**{load['ram_added_mb']:.0f} MB** of RAM. While classifying photos the whole "
        f"program used at most **{inf['process_ram_mb']['peak']:.0f} MB** of RAM "
        f"(including Python and TensorFlow themselves).",
        f"- Classifying **one photo** takes **{lat['mean']:.1f} ms** on average "
        f"(median {lat['median']:.1f} ms; 95% of the {lat['runs']} runs finished within "
        f"{lat['p95']:.1f} ms). That is roughly {1000 / lat['mean']:.0f} photos per second, "
        "one at a time - fast enough to feel instant in the web app.",
        f"- Reading and resizing the photo first adds about "
        f"{report['preprocessing_ms_per_image']:.1f} ms, so from photo file to answer takes "
        f"about {lat['mean'] + report['preprocessing_ms_per_image']:.0f} ms.",
        f"- In **batches of {thr['batch_size']}** the computer classifies about "
        f"**{thr['images_per_second']:.0f} photos per second** "
        f"({thr['ms_per_image']:.1f} ms per photo).",
        f"- While predicting, the program used on average "
        f"{inf['process_cpu_percent_of_machine']['mean']:.0f}% of the whole processor "
        f"(about {inf['process_cpu_cores_used']['mean']:.1f} cores' worth of work), "
        f"with a peak of {inf['process_cpu_percent_of_machine']['peak']:.0f}%.",
    ]
    if training:
        ram = training["process_ram_mb"]
        cpu = training["process_cpu_percent_of_machine"]
        mean_epochs = training.get("mean_epoch_seconds", {})
        lines += [
            "",
            "## Training",
            "",
            f"- Training on {training['n_train_images']:,} images took "
            f"**{training['total_time_s'] / 60:.1f} minutes** in total"
            + (" (quick smoke test only)" if training.get("quick_smoke_test") else "") + ".",
            f"- An epoch took on average {mean_epochs.get('stage1', 0):.0f} s in stage 1 "
            f"(frozen base) and {mean_epochs.get('stage2', 0):.0f} s in stage 2 (fine-tuning).",
            f"- The training program used at most **{ram['peak'] / 1024:.1f} GB** of RAM "
            f"(on average {ram['mean'] / 1024:.1f} GB).",
            f"- It kept the processor busy: on average {cpu['mean']:.0f}% of all cores, "
            f"peaking at {cpu['peak']:.0f}%. No GPU was needed.",
            "- See resources_training.png for RAM and CPU over time.",
        ]
    elif history and history.get("train_time_minutes"):
        lines += [
            "",
            "## Training",
            "",
            f"- This model was trained before resource monitoring was added. Its training "
            f"history records **{history['train_time_minutes']:.0f} minutes** of training "
            f"({history.get('stage1_epochs')} + {history.get('stage2_epochs')} epochs) on "
            f"{history.get('trained_on', 'a CPU')}. RAM and CPU were not recorded for that run.",
        ]
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    """Run every measurement and write the JSON and Markdown reports."""
    args = parse_args(argv)
    paths = config.dataset_paths(args.dataset)
    model_path = args.model or paths["model_path"]
    if not model_path.exists():
        sys.exit(f"Model not found at {model_path}. "
                 f"Train it first: python src/train.py --dataset {args.dataset}")
    out_dir = paths["resources_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading test images...")
    images, preprocessing_ms = load_test_images(args.dataset, THROUGHPUT_BATCH_SIZE)

    monitor = ResourceMonitor(interval=0.25).start()

    print(f"Loading the model from {model_path}")
    ram_before = process_ram_mb()
    start = time.perf_counter()
    model = keras.models.load_model(model_path, compile=False)  # as the web app does
    load_seconds = time.perf_counter() - start
    ram_after = process_ram_mb()

    monitor.mark("inference starts")
    inference_start = monitor.elapsed()
    print(f"Timing {args.runs} single-image predictions (after {WARM_UP_RUNS} warm-up runs)...")
    timings = time_single_image(model, images, args.runs)
    print(f"Timing batches of {THROUGHPUT_BATCH_SIZE}...")
    throughput = time_batches(model, images)
    monitor.stop()

    print("Counting parameters...")
    parameters = count_parameters()

    report = {
        "dataset": args.dataset,
        "model_path": model_path.relative_to(PROJECT_ROOT).as_posix()
        if model_path.is_relative_to(PROJECT_ROOT) else str(model_path),
        "model_file_mb": round(model_path.stat().st_size / BYTES_PER_MB, 2),
        "parameters": parameters,
        "model_loading": {
            "seconds": round(load_seconds, 2),
            "process_ram_before_mb": round(ram_before, 1),
            "process_ram_after_mb": round(ram_after, 1),
            "ram_added_mb": round(ram_after - ram_before, 1),
        },
        "preprocessing_ms_per_image": round(preprocessing_ms, 2),
        "single_image_latency_ms": {
            "runs": len(timings),
            "warm_up_runs": WARM_UP_RUNS,
            "batch_size": 1,
            "mean": round(float(np.mean(timings)), 2),
            "median": round(float(np.median(timings)), 2),
            "p95": round(float(np.percentile(timings, 95)), 2),
            "min": round(float(np.min(timings)), 2),
            "max": round(float(np.max(timings)), 2),
        },
        "batch_throughput": throughput,
        "during_inference": phase_stats(monitor, inference_start),
        "whole_benchmark": monitor.summary(),
        "machine": machine_info(),
        "tensorflow_threads": "default (TensorFlow uses all available cores)",
    }
    json_path = out_dir / "resources_inference.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    training_path = out_dir / "resources_training.json"
    training = json.loads(training_path.read_text(encoding="utf-8")) if training_path.exists() else None
    history_path = paths["results_dir"] / "history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else None
    summary_path = out_dir / "resources_summary.md"
    write_summary(report, training, history, summary_path)

    print(summary_path.read_text(encoding="utf-8"))
    print(f"Written: {json_path}\n         {summary_path}")


if __name__ == "__main__":
    main()
