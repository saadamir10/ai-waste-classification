"""
Flask web interface for the AI-Based Waste Classification System (Phase 4).

A user uploads (or photographs) a single item of waste and the trained
MobileNetV2 model predicts which of the six TrashNet materials it is made of,
together with a confidence score and a short disposal tip.

Run it from the project root with either of:
    python app/app.py
    flask --app app/app.py run
and then open http://127.0.0.1:5000 in a web browser.

Routes
    GET  /                     upload page
    GET  /about                project summary and test-set performance
    GET  /results/<filename>   evaluation charts from the results folder
    POST /api/predict          classify one image sent in the form field
                               "image" and return the result as JSON; add
                               the form field or query "explain=1" to also
                               get a Grad-CAM heat map ("heatmap_png")
"""

from __future__ import annotations

import base64
import io
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from flask import Flask, Response, abort, jsonify, render_template, request, send_from_directory
from PIL import Image, ImageOps
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

# config.py lives in the project root, one folder above this file. Adding the
# root to the import path means the app can be started from any folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402  (must come after the import path is set up)

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
HOST = "127.0.0.1"
PORT = 5000

ALLOWED_EXTENSIONS = ("jpg", "jpeg", "png", "webp", "bmp")
# The formats Pillow reports once it has opened a file. "MPO" is the name it
# gives to some JPEG photos taken on phones, so it is accepted too.
ALLOWED_IMAGE_FORMATS = {"JPEG", "MPO", "PNG", "WEBP", "BMP"}

MAX_UPLOAD_MB = 10
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

# If the top probability is below this value the page warns the user that
# the model is not sure about its answer.
LOW_CONFIDENCE_THRESHOLD = 0.60

# The only files the /results route is allowed to serve.
RESULT_IMAGES = ("confusion_matrix.png", "training_curves.png", "misclassified_examples.png")

MODEL_MISSING_MESSAGE = (
    "The model has not been trained yet. Run src/train.py to create "
    "models/waste_classifier.keras, then try again."
)

# Short, general disposal advice for each class (UK household recycling).
DISPOSAL_TIPS = {
    "cardboard": (
        "Cardboard is widely recyclable. Flatten boxes, remove tape and plastic "
        "packaging, and keep them dry. Greasy or food-stained card, such as "
        "pizza boxes, usually belongs in general or food waste."
    ),
    "glass": (
        "Glass bottles and jars are recyclable. Empty and rinse them, then use "
        "your glass collection or a local bottle bank. Window glass, mirrors, "
        "ovenware and drinking glasses are different materials, so keep them out."
    ),
    "metal": (
        "Food tins and drinks cans are recyclable. Empty and rinse them; clean, "
        "scrunched-up foil and empty aerosols are usually accepted too. Never put "
        "batteries or electricals in the bin; take them to a collection point."
    ),
    "paper": (
        "Clean, dry paper such as newspapers, magazines, envelopes and office "
        "paper can be recycled. Tissues, kitchen roll and paper soiled with food "
        "or grease cannot."
    ),
    "plastic": (
        "Plastic bottles, pots, tubs and trays are recyclable in most areas. "
        "Empty and rinse them first and leave the lids on bottles. Plastic bags "
        "and film are often collected separately at supermarkets."
    ),
    "trash": (
        "This looks like general waste that cannot easily be recycled, so it "
        "belongs in your general waste bin. If it has any recyclable parts, such "
        "as packaging, separate those out first."
    ),
}
DEFAULT_TIP = "Check your local council's guidance on how to dispose of this item."


class InvalidImageError(Exception):
    """Raised when an uploaded file cannot be used as an image."""


# ---------------------------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------------------------
def has_allowed_extension(filename: str) -> bool:
    """Return True if the file name ends in one of the supported image extensions."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Turn the bytes of an uploaded image into the input the model expects.

    This follows the model contract: RGB, 224 x 224 pixels, float32 values in
    the range 0-255, in a batch of one, so the result has shape
    (1, 224, 224, 3). The pixel values are deliberately NOT scaled here,
    because the MobileNetV2 scaling is a layer inside the saved model.

    Raises InvalidImageError if the bytes are not a readable image in one of
    the supported formats.
    """
    try:
        image = Image.open(io.BytesIO(image_bytes))
        if image.format not in ALLOWED_IMAGE_FORMATS:
            raise InvalidImageError(
                "Unsupported image format. Please upload a JPG, PNG, WebP or BMP image."
            )
        # Phone cameras often save photos sideways and record the rotation in
        # the EXIF data; exif_transpose turns the pixels the right way up.
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")
        # Bilinear resampling matches the resizing used on the training images.
        image = image.resize((config.IMG_SIZE, config.IMG_SIZE), Image.Resampling.BILINEAR)
    # Damaged files raise OSError (which includes Pillow's UnidentifiedImageError),
    # SyntaxError or ValueError; images with an absurd number of pixels raise
    # DecompressionBombError.
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
        raise InvalidImageError(
            "The file could not be read as an image. It may be damaged; "
            "please try a different photo."
        ) from error

    pixels = np.asarray(image, dtype=np.float32)
    return np.expand_dims(pixels, axis=0)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def load_class_names(path: Path) -> list[str]:
    """
    Read the class names saved next to the model by the training script.

    Falls back to config.CLASS_NAMES if the file is missing or invalid.
    """
    try:
        names = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return list(config.CLASS_NAMES)
    if isinstance(names, list) and names and all(isinstance(name, str) for name in names):
        return names
    return list(config.CLASS_NAMES)


class WasteClassifier:
    """
    Wrapper around the trained Keras model.

    The model is loaded the first time a prediction is requested, not when the
    app starts. Importing TensorFlow and loading the network takes a few
    seconds, so this keeps the pages quick to open and lets the app run (with a
    helpful message) before a model has been trained. Once loaded, the model
    stays in memory and is reused for every later request.
    """

    def __init__(self, model_path: Path, class_names_path: Path) -> None:
        self.model_path = Path(model_path)
        self.class_names_path = Path(class_names_path)
        self._model = None
        # Stops two simultaneous requests from both loading the model.
        self._lock = threading.Lock()

    def is_available(self) -> bool:
        """Return True if the trained model file exists."""
        return self.model_path.is_file()

    @property
    def class_names(self) -> list[str]:
        """Class names in the same order as the model's outputs."""
        return load_class_names(self.class_names_path)

    def _get_model(self):
        """Return the Keras model, loading it from disk on first use."""
        with self._lock:
            if self._model is None:
                # Imported here so TensorFlow is only loaded when it is needed.
                import keras

                # compile=False: the optimiser and loss are only needed for training.
                self._model = keras.models.load_model(self.model_path, compile=False)
        return self._model

    def predict(self, batch: np.ndarray) -> tuple[dict[str, float], float]:
        """
        Classify a preprocessed batch containing one image.

        Returns the probability of each class (keyed by class name) and the
        time taken by the model itself, in milliseconds.
        """
        model = self._get_model()
        class_names = self.class_names

        start = time.perf_counter()
        # predict_on_batch runs the model in inference mode, so the data
        # augmentation layers inside it are switched off.
        probabilities = model.predict_on_batch(batch)[0]
        inference_ms = (time.perf_counter() - start) * 1000

        if len(probabilities) != len(class_names):
            raise RuntimeError(
                f"The model returned {len(probabilities)} scores but "
                f"{len(class_names)} class names were found."
            )
        scores = {name: float(p) for name, p in zip(class_names, probabilities)}
        return scores, inference_ms

    def explain(self, batch: np.ndarray, class_index: int) -> tuple[str, float]:
        """
        Make a Grad-CAM picture showing which parts of the image the model
        relied on for ``class_index`` (see src/explain.py).

        Uses the model that is already loaded, so this only costs one extra
        forward and backward pass. Returns the overlay as a PNG data URL,
        ready to use as the ``src`` of an <img> tag, and the time taken in
        milliseconds.
        """
        # Imported here so TensorFlow is only loaded when it is needed.
        from src.explain import gradcam, overlay

        model = self._get_model()
        start = time.perf_counter()
        heatmap = gradcam(model, batch, class_index)
        picture = overlay(batch[0].astype(np.uint8), heatmap)
        buffer = io.BytesIO()
        Image.fromarray(picture).save(buffer, format="PNG")
        explain_ms = (time.perf_counter() - start) * 1000
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}", explain_ms


# ---------------------------------------------------------------------------
# Evaluation results (shown on the About page)
# ---------------------------------------------------------------------------
def load_metrics(results_dir: Path) -> dict[str, Any] | None:
    """Read metrics.json from the results folder, or return None if it is unavailable."""
    try:
        metrics = json.loads((results_dir / config.METRICS_PATH.name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return metrics if isinstance(metrics, dict) else None


def _number(value: Any) -> int | float | None:
    """Return the value if it is a number, otherwise None."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    return None


def summarise_metrics(metrics: dict[str, Any], class_names: list[str]) -> dict[str, Any]:
    """
    Pick out the figures shown on the About page from metrics.json.

    Missing or malformed values become None (shown as a dash), so an old or
    partly written metrics file cannot break the page.
    """
    per_class = metrics.get("per_class")
    if not isinstance(per_class, dict):
        per_class = {}

    rows = []
    for name in class_names:
        scores = per_class.get(name)
        if isinstance(scores, dict):
            rows.append({
                "name": name,
                "precision": _number(scores.get("precision")),
                "recall": _number(scores.get("recall")),
                "f1": _number(scores.get("f1")),
                "support": _number(scores.get("support")),
            })

    # The confusion matrix table is only shown if it is a square grid with one
    # row and one column per class.
    matrix = metrics.get("confusion_matrix")
    size = len(class_names)
    is_valid_matrix = (
        isinstance(matrix, list)
        and len(matrix) == size
        and all(isinstance(row, list) and len(row) == size for row in matrix)
    )

    summary = {key: _number(metrics.get(key)) for key in (
        "test_accuracy", "test_loss", "macro_f1", "weighted_f1",
        "n_train", "n_val", "n_test",
        "stage1_epochs", "stage2_epochs", "train_time_minutes",
    )}
    summary["trained_on"] = metrics.get("trained_on")
    summary["tensorflow_version"] = metrics.get("tensorflow_version")
    summary["dataset"] = metrics.get("dataset", "trashnet")
    summary["per_class"] = rows
    summary["confusion_matrix"] = matrix if is_valid_matrix else None
    return summary


def find_result_images(results_dir: Path) -> dict[str, int]:
    """
    Return the result charts that exist, mapped to their modification time.

    The time is added to the image URL so that a browser fetches the new chart
    after the model is retrained instead of showing an old cached copy.
    """
    return {
        name: int((results_dir / name).stat().st_mtime)
        for name in RESULT_IMAGES
        if (results_dir / name).is_file()
    }


# ---------------------------------------------------------------------------
# Template filters and helpers
# ---------------------------------------------------------------------------
def format_percent(value: Any, decimals: int = 1) -> str:
    """Jinja filter: show a 0-1 fraction as a percentage, e.g. 0.913 -> '91.3%'."""
    if _number(value) is None:
        return "—"
    return f"{value * 100:.{decimals}f}%"


def format_decimal(value: Any, decimals: int = 2) -> str:
    """Jinja filter: show a number with a fixed number of decimal places."""
    if _number(value) is None:
        return "—"
    return f"{value:.{decimals}f}"


def wants_explanation() -> bool:
    """True if the request asked for a heat map with explain=1 (form field or query)."""
    value = request.form.get("explain") or request.args.get("explain") or ""
    return value.strip().lower() in ("1", "true", "on", "yes")


def json_error(message: str, status: int) -> tuple[Response, int]:
    """Build a JSON error response such as {"error": "..."} with an HTTP status code."""
    return jsonify(error=message), status


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------
def create_app(
    model_path: Path | str = config.MODEL_PATH,
    class_names_path: Path | str = config.CLASS_NAMES_PATH,
    results_dir: Path | str = config.RESULTS_DIR,
) -> Flask:
    """
    Create and configure the Flask application.

    The paths default to the locations in config.py. The tests pass in their
    own paths so they can use a small stand-in model and temporary results.
    """
    app = Flask(__name__)
    # Requests larger than this are rejected before the file is read. A little
    # extra is allowed for the form encoding that surrounds the file itself.
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES + 64 * 1024
    app.add_template_filter(format_percent, "percent")
    app.add_template_filter(format_decimal, "decimal")

    classifier = WasteClassifier(model_path, class_names_path)
    results_dir = Path(results_dir)

    @app.get("/")
    def index() -> str:
        """Home page: upload or photograph an item and classify it."""
        return render_template(
            "index.html",
            model_ready=classifier.is_available(),
            model_missing_message=MODEL_MISSING_MESSAGE,
            class_names=classifier.class_names,
            allowed_extensions=ALLOWED_EXTENSIONS,
            max_upload_mb=MAX_UPLOAD_MB,
            max_upload_bytes=MAX_UPLOAD_BYTES,
            threshold_percent=round(LOW_CONFIDENCE_THRESHOLD * 100),
        )

    @app.get("/about")
    def about() -> str:
        """About page: project summary and the model's test-set performance."""
        class_names = classifier.class_names
        metrics = load_metrics(results_dir)
        return render_template(
            "about.html",
            class_names=class_names,
            performance=summarise_metrics(metrics, class_names) if metrics else None,
            images=find_result_images(results_dir),
            split=(config.TRAIN_FRACTION, config.VAL_FRACTION, config.TEST_FRACTION),
            img_size=config.IMG_SIZE,
            threshold_percent=round(LOW_CONFIDENCE_THRESHOLD * 100),
        )

    @app.get("/results/<filename>")
    def result_image(filename: str) -> Response:
        """Serve one of the evaluation charts, and nothing else, from the results folder."""
        if filename not in RESULT_IMAGES:
            abort(404)
        return send_from_directory(results_dir, filename)

    @app.post("/api/predict")
    def predict() -> Response | tuple[Response, int]:
        """
        Classify the image uploaded in the form field "image".

        Returns JSON: the predicted class, its confidence, the probability of
        every class, whether the confidence is below the warning threshold,
        the model's inference time in milliseconds and a disposal tip.

        If the request includes explain=1 (as a form field or in the query
        string), the JSON also contains "heatmap_png": a Grad-CAM overlay of
        the resized photo as a PNG data URL, and "explain_ms", the time it
        took. Without explain=1 the response is exactly as before.
        """
        upload = request.files.get("image")
        if upload is None or not upload.filename:
            return json_error("No image was uploaded. Please choose a photo to classify.", 400)
        if not has_allowed_extension(upload.filename):
            allowed = ", ".join(ext.upper() for ext in ALLOWED_EXTENSIONS)
            return json_error(f"Unsupported file type. Please upload one of: {allowed}.", 400)
        if not classifier.is_available():
            return json_error(MODEL_MISSING_MESSAGE, 503)

        try:
            batch = preprocess_image(upload.read())
        except InvalidImageError as error:
            return json_error(str(error), 400)

        try:
            probabilities, inference_ms = classifier.predict(batch)
        except Exception:
            # Any failure here (for example a damaged model file) is logged in
            # full on the server, while the user sees a short, friendly message.
            app.logger.exception("Prediction failed")
            return json_error(
                "Sorry, something went wrong while classifying the image. Please try again.", 500
            )

        predicted_class = max(probabilities, key=probabilities.get)
        confidence = probabilities[predicted_class]
        result = {
            "class": predicted_class,
            "confidence": round(confidence, 4),
            "probabilities": {name: round(p, 4) for name, p in probabilities.items()},
            "low_confidence": confidence < LOW_CONFIDENCE_THRESHOLD,
            "inference_ms": round(inference_ms, 1),
            "tip": DISPOSAL_TIPS.get(predicted_class, DEFAULT_TIP),
        }

        if wants_explanation():
            class_index = list(probabilities).index(predicted_class)
            try:
                result["heatmap_png"], explain_ms = classifier.explain(batch, class_index)
                result["explain_ms"] = round(explain_ms, 1)
            except Exception:
                # The prediction is still useful without the picture, so it is
                # returned anyway; the page then says the explanation is unavailable.
                app.logger.exception("Grad-CAM explanation failed")
        return jsonify(result)

    @app.errorhandler(RequestEntityTooLarge)
    def file_too_large(error: RequestEntityTooLarge) -> tuple[Response, int]:
        """Explain the upload limit instead of showing a generic 413 page."""
        return json_error(
            f"The file is too large. Please upload an image smaller than {MAX_UPLOAD_MB} MB.", 413
        )

    @app.errorhandler(HTTPException)
    def http_error(error: HTTPException) -> HTTPException | tuple[Response, int]:
        """Return errors from the /api/ routes as JSON; other pages keep Flask's default."""
        if request.path.startswith("/api/"):
            return json_error(error.description, error.code)
        return error

    return app


def create_default_app() -> Flask:
    """
    Serve the best available model: the version 2 model trained on the larger
    combined dataset if it exists, otherwise the original TrashNet model.
    """
    combined = config.dataset_paths("combined")
    if Path(combined["model_path"]).is_file():
        return create_app(combined["model_path"], combined["class_names_path"], combined["results_dir"])
    return create_app()


if __name__ == "__main__":
    create_default_app().run(host=HOST, port=PORT)
