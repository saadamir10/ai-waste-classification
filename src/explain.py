"""
Visual explanations for the waste classifier with Grad-CAM.

Grad-CAM (Selvaraju et al., 2017) answers the question "which parts of the
photo made the model choose this class?". It works in four steps:

1. Run the image through the network and keep the output of the last
   convolutional block. For our model that is the MobileNetV2 base's
   7 x 7 x 1280 feature map: 1280 "detectors", each looking at a 7 x 7 grid
   of regions of the photo.
2. Work out the gradient of the chosen class score (taken just before the
   final softmax) with respect to that feature map, i.e. how much the score would rise if each detector fired
   more strongly in each region.
3. Average those gradients over the 7 x 7 grid. This gives one weight per
   detector: how important that detector is for the chosen class.
4. Add up the feature maps, each multiplied by its weight, keep only the
   positive values (ReLU) and scale the result to 0-1. Regions near 1 pushed
   the prediction towards the class the most.

The 7 x 7 map is finally enlarged to 224 x 224 so it can be laid over the
photo as a coloured "heat map" (red = most influence, blue = least).

Our model contains the MobileNetV2 base as a nested sub-model, so its inner
layers cannot simply be picked out of the outer model. Instead ``gradcam``
runs the outer model's layers one after another inside a
``tf.GradientTape`` and records the output of the last layer that produces
a 4-D (image-shaped) tensor. That works for the real model and for any other
model built as a simple chain of layers, such as the small stand-in models
used by the tests.

Run this file directly to draw a figure of Grad-CAM examples from the
held-out test set:
    python src/explain.py --dataset combined --n 12
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Make the project root (which holds config.py) importable when this file is
# run directly as a script, e.g. "python src/explain.py".
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow start-up noise

import numpy as np
import tensorflow as tf
from matplotlib import colormaps

import config

# Output files written by the command-line tool (in the dataset's results folder).
FIGURE_FILE = "gradcam_examples.png"
TIMING_FILE = "gradcam_timing.json"


# ---------------------------------------------------------------------------
# Grad-CAM
# ---------------------------------------------------------------------------
def find_target_layer(model) -> str:
    """
    Return the name of the last top-level layer whose output is 4-D.

    A 4-D output has the shape (batch, height, width, channels), i.e. it is
    still an image-like feature map. In the waste classifier this is the
    MobileNetV2 base (output 7 x 7 x 1280); everything after it (pooling,
    dropout, dense) has thrown the spatial layout away.

    Raises ValueError if the model has no such layer.
    """
    for layer in reversed(model.layers):
        shape = getattr(layer, "output", None)
        shape = getattr(shape, "shape", None)
        if shape is not None and len(shape) == 4 and not _is_input_layer(layer):
            return layer.name
    raise ValueError("The model has no layer with a 4-D (image-shaped) output to explain.")


def _is_input_layer(layer) -> bool:
    """True for the model's Input layer, which only passes the image through."""
    return type(layer).__name__ == "InputLayer"


def _is_softmax_dense(layer) -> bool:
    """True for a Dense layer with a built-in softmax, like our model's output layer."""
    activation = getattr(layer, "activation", None)
    return (type(layer).__name__ == "Dense"
            and getattr(activation, "__name__", "") == "softmax")


def gradcam(model, image_batch, class_index: int | None = None,
            target_layer: str | None = None) -> np.ndarray:
    """
    Compute a Grad-CAM heat map for the first image in ``image_batch``.

    Args:
        model: The Keras classifier. It must be a simple chain of layers
            (each layer feeds the next), like the model built by
            ``src/model.py``.
        image_batch: Raw RGB pixels (values 0-255) with shape
            (1, height, width, 3). A single image of shape (height, width, 3)
            is also accepted.
        class_index: The class to explain. ``None`` means "the class the model
            predicts".
        target_layer: Name of the layer whose feature map is used. ``None``
            picks the last layer with a 4-D output (see ``find_target_layer``).

    Returns:
        A float32 array of shape (height, width) - 224 x 224 for our model -
        with values in [0, 1]. Higher values mark regions that pushed the
        score of ``class_index`` up the most. If no region had a positive
        influence the map is all zeros.
    """
    images = tf.convert_to_tensor(image_batch, dtype=tf.float32)
    if images.shape.rank == 3:
        images = images[tf.newaxis]
    images = images[:1]  # one image at a time
    height, width = int(images.shape[1]), int(images.shape[2])
    target_layer = target_layer or find_target_layer(model)

    layers = [layer for layer in model.layers if not _is_input_layer(layer)]
    with tf.GradientTape() as tape:
        x = images
        feature_map = None
        for position, layer in enumerate(layers):
            is_last = position == len(layers) - 1
            if is_last and _is_softmax_dense(layer):
                # Use the class score *before* the softmax, as in the original
                # Grad-CAM paper. When the model is ~100% sure, the softmax
                # output hardly changes, so its gradients become tiny and noisy.
                x = tf.matmul(x, layer.kernel) + layer.bias
            else:
                # training=False switches the augmentation and dropout layers
                # off and keeps BatchNormalization in inference mode, exactly
                # as during a normal prediction.
                x = layer(x, training=False)
            if layer.name == target_layer:
                feature_map = x
                # Ask the tape to follow this tensor so we can get gradients
                # with respect to it.
                tape.watch(feature_map)
        scores = x
        if class_index is None:
            class_index = int(tf.argmax(scores[0]))  # same answer before or after softmax
        class_score = scores[0, class_index]

    if feature_map is None:
        raise ValueError(f"Layer {target_layer!r} was not found in the model.")

    # Step 2: how the class score changes with each value of the feature map.
    gradients = tape.gradient(class_score, feature_map)[0]           # (h, w, channels)
    # Step 3: one importance weight per channel (average over the grid).
    channel_weights = tf.reduce_mean(gradients, axis=(0, 1))         # (channels,)
    # Step 4: weighted sum of the channels, then keep only the positive part.
    cam = tf.reduce_sum(feature_map[0] * channel_weights, axis=-1)   # (h, w)
    cam = tf.nn.relu(cam)
    largest = tf.reduce_max(cam)
    cam = cam / largest if float(largest) > 0 else tf.zeros_like(cam)

    # Enlarge the small grid to the size of the input image.
    cam = tf.image.resize(cam[..., tf.newaxis], (height, width), method="bilinear")[..., 0]
    return np.clip(cam.numpy(), 0.0, 1.0).astype(np.float32)


def overlay(image_uint8: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """
    Blend a Grad-CAM heat map over the photo it explains.

    The heat map is coloured with matplotlib's "jet" colour map (blue for low
    values, through green and yellow, to red for high values) and mixed with
    the photo: ``(1 - alpha) * photo + alpha * colours``.

    Args:
        image_uint8: The photo as an RGB array of shape (height, width, 3).
        heatmap: Values in [0, 1] with shape (height, width).
        alpha: How strongly the colours cover the photo (0 = photo only,
            1 = colours only).

    Returns:
        An RGB uint8 array with the same shape as ``image_uint8``.
    """
    image = np.asarray(image_uint8, dtype=np.float32)
    colours = colormaps["jet"](np.clip(heatmap, 0.0, 1.0))[..., :3] * 255.0  # drop the alpha channel
    blended = (1.0 - alpha) * image + alpha * colours
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Command-line tool: example figure and timing
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description="Draw Grad-CAM examples from the test set.")
    parser.add_argument("--dataset", choices=config.DATASET_CHOICES, default=config.DATASET,
                        help="which dataset's model and test split to use")
    parser.add_argument("--n", type=int, default=12,
                        help="number of examples: half correct (one per class), half misclassified")
    parser.add_argument("--timing-runs", type=int, default=20,
                        help="number of images used to measure the Grad-CAM time")
    return parser.parse_args(argv)


def load_image(path: str) -> np.ndarray:
    """Read and resize one test image exactly like the evaluation pipeline does."""
    from src import data

    image, _ = data._load_and_resize(tf.constant(path), tf.constant(0))
    return image.numpy()  # uint8, (224, 224, 3)


def choose_examples(y_true: np.ndarray, y_pred: np.ndarray, confidence: np.ndarray,
                    n: int) -> list[int]:
    """
    Pick the test images to show.

    The first half are correct predictions (the most confident one of each
    class, cycling through the classes); the second half are misclassified
    images (the most confident mistakes, at most one per true class first, so
    several classes are represented).
    """
    n_correct = n - n // 2
    n_wrong = n // 2

    correct = []
    by_class = {c: [i for i in np.argsort(-confidence) if y_true[i] == c and y_pred[i] == c]
                for c in range(config.NUM_CLASSES)}
    while len(correct) < n_correct and any(by_class.values()):
        for c in range(config.NUM_CLASSES):
            if by_class[c] and len(correct) < n_correct:
                correct.append(int(by_class[c].pop(0)))

    wrong_sorted = [int(i) for i in np.argsort(-confidence) if y_true[i] != y_pred[i]]
    wrong, seen_classes = [], set()
    for i in wrong_sorted:  # first pass: one mistake per true class
        if len(wrong) < n_wrong and y_true[i] not in seen_classes:
            wrong.append(i)
            seen_classes.add(y_true[i])
    for i in wrong_sorted:  # second pass: fill up with the next most confident
        if len(wrong) < n_wrong and i not in wrong:
            wrong.append(i)
    return correct + wrong


def draw_figure(images, heatmaps, y_true, y_pred, confidence, n_correct, path: Path) -> None:
    """Draw each example as a pair of panels: the photo and its Grad-CAM overlay."""
    import matplotlib

    matplotlib.use("Agg")  # draw straight to a file; no window is needed
    import matplotlib.pyplot as plt

    pairs_per_row = 3
    n_rows = int(np.ceil(len(images) / pairs_per_row))
    fig, axes = plt.subplots(n_rows, pairs_per_row * 2,
                             figsize=(2.6 * pairs_per_row * 2, 3.0 * n_rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for k, (image, heatmap) in enumerate(zip(images, heatmaps)):
        row, col = divmod(k, pairs_per_row)
        ax_photo, ax_cam = axes[row, 2 * col], axes[row, 2 * col + 1]
        correct = y_true[k] == y_pred[k]
        ax_photo.imshow(image)
        ax_photo.set_title(f"True: {config.CLASS_NAMES[y_true[k]]}", fontsize=9)
        ax_cam.imshow(overlay(image, heatmap))
        ax_cam.set_title(
            f"Pred: {config.CLASS_NAMES[y_pred[k]]} ({confidence[k]:.0%})",
            fontsize=9, color="#1d7547" if correct else "#b00020",
        )
    fig.suptitle(
        f"Grad-CAM on held-out test images: first {n_correct} correct, "
        f"then {len(images) - n_correct} misclassified\n"
        "(red = regions that influenced the predicted class most)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    """Explain a selection of test images and measure the Grad-CAM time."""
    import keras
    from src import data

    args = parse_args(argv)
    paths = config.dataset_paths(args.dataset)
    model_path = paths["model_path"]
    if not Path(model_path).is_file():
        sys.exit(f"Model not found at {model_path}. Train it first: "
                 f"python src/train.py --dataset {args.dataset}")
    model = keras.models.load_model(model_path, compile=False)
    target = find_target_layer(model)
    print(f"Loaded {model_path}; Grad-CAM uses layer {target!r}")

    # Same seed as training, so these are exactly the held-out test images.
    test_split = data.load_splits(dataset=args.dataset)["test"]
    print(f"Predicting {len(test_split.paths)} test images...")
    probabilities = model.predict(data.make_dataset(test_split, training=False), verbose=0)
    y_true = test_split.labels
    y_pred = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)

    chosen = choose_examples(y_true, y_pred, confidence, args.n)
    n_correct = sum(int(y_true[i] == y_pred[i]) for i in chosen)
    images = [load_image(test_split.paths[i]) for i in chosen]
    heatmaps = [gradcam(model, image[np.newaxis].astype(np.float32), int(y_pred[i]))
                for image, i in zip(images, chosen)]

    results_dir = paths["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    figure_path = results_dir / FIGURE_FILE
    draw_figure(images, heatmaps, y_true[chosen], y_pred[chosen], confidence[chosen],
                n_correct, figure_path)
    print(f"Figure written to {figure_path}")

    # Timing: Grad-CAM on single images, as the web app does it. One warm-up
    # run first, because the first call also sets TensorFlow up.
    gradcam(model, images[0][np.newaxis].astype(np.float32))
    timing_images = [load_image(p) for p in test_split.paths[:args.timing_runs]]
    times_ms = []
    for image in timing_images:
        start = time.perf_counter()
        gradcam(model, image[np.newaxis].astype(np.float32))
        times_ms.append((time.perf_counter() - start) * 1000)
    timing = {
        "dataset": args.dataset,
        "model": Path(model_path).relative_to(config.PROJECT_ROOT).as_posix(),
        "target_layer": target,
        "device": "CPU",
        "runs": len(times_ms),
        "mean_ms": round(float(np.mean(times_ms)), 1),
        "median_ms": round(float(np.median(times_ms)), 1),
        "min_ms": round(float(np.min(times_ms)), 1),
        "max_ms": round(float(np.max(times_ms)), 1),
        "note": "Time per image for one Grad-CAM map (forward pass + gradient), "
                "measured after one warm-up call, batch size 1.",
        "tensorflow_version": tf.__version__,
        "measured_on": time.strftime("%Y-%m-%d %H:%M"),
    }
    (results_dir / TIMING_FILE).write_text(json.dumps(timing, indent=2), encoding="utf-8")
    print(f"Grad-CAM time per image on CPU: mean {timing['mean_ms']} ms "
          f"(median {timing['median_ms']} ms, {timing['runs']} runs)")


if __name__ == "__main__":
    main()
