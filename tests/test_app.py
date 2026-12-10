"""
Tests for the Flask web interface (app/app.py).

The real model takes a long time to train, so these tests build a tiny
stand-in Keras model with the same contract (input (None, 224, 224, 3) with
pixel values 0-255, softmax output (None, 6)) and point the app at it through
the create_app() factory. Results files are written to temporary folders, so
nothing in the project's models/ or results/ folders is read or changed.

Run with:  python -m pytest tests/test_app.py
"""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from app.app import LOW_CONFIDENCE_THRESHOLD, MAX_UPLOAD_BYTES, create_app, preprocess_image  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers and fixtures
# ---------------------------------------------------------------------------
def make_image_bytes(image_format: str = "PNG", size: tuple[int, int] = (64, 48),
                     colour: tuple[int, int, int] = (40, 160, 90)) -> bytes:
    """Create a small solid-colour image in memory and return its encoded bytes."""
    buffer = io.BytesIO()
    Image.new("RGB", size, colour).save(buffer, format=image_format)
    return buffer.getvalue()


def upload(client, data: bytes, filename: str):
    """POST the given bytes to /api/predict as the form field "image"."""
    return client.post(
        "/api/predict",
        data={"image": (io.BytesIO(data), filename)},
        content_type="multipart/form-data",
    )


@pytest.fixture(scope="session")
def stand_in_model_path(tmp_path_factory) -> Path:
    """Build and save a tiny untrained model that follows the real model's contract."""
    import keras

    inputs = keras.Input(shape=(config.IMG_SIZE, config.IMG_SIZE, 3))
    # Same scaling as the real model: 0-255 pixels -> MobileNetV2's -1 to 1 range.
    x = keras.layers.Rescaling(1.0 / 127.5, offset=-1.0)(inputs)
    x = keras.layers.GlobalAveragePooling2D()(x)
    outputs = keras.layers.Dense(config.NUM_CLASSES, activation="softmax")(x)
    model = keras.Model(inputs, outputs)

    path = tmp_path_factory.mktemp("model") / "stand_in.keras"
    model.save(path)
    return path


@pytest.fixture
def results_dir(tmp_path) -> Path:
    """An empty, temporary results folder."""
    folder = tmp_path / "results"
    folder.mkdir()
    return folder


@pytest.fixture
def client(stand_in_model_path, results_dir, tmp_path):
    """A Flask test client for an app that uses the stand-in model."""
    app = create_app(
        model_path=stand_in_model_path,
        class_names_path=tmp_path / "class_names.json",  # missing, so config.CLASS_NAMES is used
        results_dir=results_dir,
    )
    app.config["TESTING"] = True
    return app.test_client()


@pytest.fixture
def client_without_model(results_dir, tmp_path):
    """A Flask test client for an app whose model has not been trained yet."""
    app = create_app(
        model_path=tmp_path / "missing.keras",
        class_names_path=tmp_path / "class_names.json",
        results_dir=results_dir,
    )
    app.config["TESTING"] = True
    return app.test_client()


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def test_preprocess_follows_model_contract():
    """Images become a float32 batch of shape (1, 224, 224, 3) with unscaled 0-255 values."""
    batch = preprocess_image(make_image_bytes(size=(300, 200), colour=(200, 100, 50)))

    assert batch.shape == (1, config.IMG_SIZE, config.IMG_SIZE, 3)
    assert batch.dtype == np.float32
    # A solid colour must keep its original 0-255 values (no extra scaling).
    assert np.allclose(batch[0, 112, 112], [200, 100, 50], atol=1)


def test_preprocess_applies_exif_orientation():
    """A sideways phone photo is rotated upright using its EXIF orientation tag."""
    # Left half red, right half blue, saved with orientation 6 ("rotate 90° clockwise").
    image = Image.new("RGB", (200, 100), (255, 0, 0))
    image.paste((0, 0, 255), (100, 0, 200, 100))
    exif = Image.Exif()
    exif[0x0112] = 6  # 0x0112 is the EXIF orientation tag
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95, exif=exif)

    batch = preprocess_image(buffer.getvalue())

    # After rotating clockwise the red half is at the top and the blue half at the bottom.
    top, bottom = batch[0, 20, 112], batch[0, -20, 112]
    assert top[0] > 200 and top[2] < 60
    assert bottom[2] > 200 and bottom[0] < 60


# ---------------------------------------------------------------------------
# Home page and prediction API
# ---------------------------------------------------------------------------
def test_home_page_renders(client):
    response = client.get("/")
    page = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "Waste Classifier" in page
    assert 'id="upload-form"' in page
    assert "Model not trained yet" not in page


@pytest.mark.parametrize("image_format, filename", [("PNG", "item.png"), ("JPEG", "item.jpg")])
def test_predict_returns_probabilities(client, image_format, filename):
    response = upload(client, make_image_bytes(image_format), filename)
    data = response.get_json()

    assert response.status_code == 200
    assert data["class"] in config.CLASS_NAMES
    assert set(data["probabilities"]) == set(config.CLASS_NAMES)
    assert sum(data["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)
    assert data["confidence"] == pytest.approx(max(data["probabilities"].values()), abs=1e-4)
    assert data["low_confidence"] == (data["confidence"] < LOW_CONFIDENCE_THRESHOLD)
    assert data["inference_ms"] >= 0
    assert data["tip"]


def test_predict_without_file_returns_400(client):
    response = client.post("/api/predict", data={}, content_type="multipart/form-data")

    assert response.status_code == 400
    assert "No image" in response.get_json()["error"]


def test_predict_rejects_wrong_file_type(client):
    response = upload(client, b"just some notes", "notes.txt")

    assert response.status_code == 400
    assert "Unsupported file type" in response.get_json()["error"]


@pytest.mark.parametrize("data", [
    b"this is not really an image",
    make_image_bytes("PNG", size=(224, 224))[:150],  # a truncated PNG file
])
def test_predict_rejects_corrupt_image(client, data):
    response = upload(client, data, "photo.png")

    assert response.status_code == 400
    assert "could not be read" in response.get_json()["error"]


def test_predict_rejects_oversized_upload(client):
    too_big = b"0" * (MAX_UPLOAD_BYTES + 1024 * 1024)
    response = upload(client, too_big, "huge.jpg")

    assert response.status_code == 413
    assert "too large" in response.get_json()["error"]


# ---------------------------------------------------------------------------
# Missing model
# ---------------------------------------------------------------------------
def test_home_page_explains_missing_model(client_without_model):
    response = client_without_model.get("/")
    page = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "Model not trained yet" in page
    assert "src/train.py" in page


def test_predict_without_model_returns_friendly_error(client_without_model):
    response = upload(client_without_model, make_image_bytes(), "item.png")

    assert response.status_code == 503
    assert "not been trained yet" in response.get_json()["error"]


# ---------------------------------------------------------------------------
# About page and results charts
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("metrics_text", [None, "{ this is not valid JSON"])
def test_about_page_without_results(client, results_dir, metrics_text):
    """The About page still renders when metrics.json is missing or damaged."""
    if metrics_text is not None:
        (results_dir / "metrics.json").write_text(metrics_text, encoding="utf-8")

    response = client.get("/about")
    page = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "Results not available yet" in page
    assert "MobileNetV2" in page


def test_about_page_shows_metrics_and_charts(client, results_dir):
    metrics = {
        "test_accuracy": 0.9132,
        "test_loss": 0.2871,
        "macro_f1": 0.8934,
        "weighted_f1": 0.9101,
        "per_class": {
            name: {"precision": 0.9, "recall": 0.88, "f1": 0.89, "support": 60}
            for name in config.CLASS_NAMES
        },
        "confusion_matrix": [
            [10 if row == col else 1 for col in range(config.NUM_CLASSES)]
            for row in range(config.NUM_CLASSES)
        ],
        "n_train": 1768, "n_val": 379, "n_test": 380,
        "stage1_epochs": 12, "stage2_epochs": 18,
        "train_time_minutes": 41.5,
        "tensorflow_version": "2.20.0",
        "trained_on": "CPU (local)",
    }
    (results_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (results_dir / "confusion_matrix.png").write_bytes(make_image_bytes("PNG"))

    page = client.get("/about").get_data(as_text=True)

    assert "91.3%" in page                      # test accuracy
    assert "0.89" in page                       # macro F1
    assert "Cardboard" in page                  # per-class table
    assert "CPU (local)" in page
    assert "/results/confusion_matrix.png" in page
    assert "/results/training_curves.png" not in page  # not created, so not shown

    chart = client.get("/results/confusion_matrix.png")
    assert chart.status_code == 200
    assert chart.mimetype == "image/png"


@pytest.mark.parametrize("filename", ["metrics.json", "training_curves.png", "..%2Fconfig.py"])
def test_results_route_only_serves_existing_charts(client, results_dir, filename):
    """Only the known chart files can be fetched, and only if they exist."""
    (results_dir / "metrics.json").write_text("{}", encoding="utf-8")

    assert client.get(f"/results/{filename}").status_code == 404


# ---------------------------------------------------------------------------
# Grad-CAM explanation (explain=1)
# ---------------------------------------------------------------------------
EXPECTED_KEYS = {"class", "confidence", "probabilities", "low_confidence", "inference_ms", "tip"}


def test_predict_without_explain_is_unchanged(client):
    """Without explain=1 the response has exactly the original keys (no heat map)."""
    data = upload(client, make_image_bytes(), "item.png").get_json()

    assert set(data) == EXPECTED_KEYS


@pytest.mark.parametrize("how", ["form", "query"])
def test_predict_with_explain_returns_heatmap(client, how):
    form = {"image": (io.BytesIO(make_image_bytes(size=(300, 200))), "item.png")}
    url = "/api/predict"
    if how == "form":
        form["explain"] = "1"
    else:
        url += "?explain=1"
    response = client.post(url, data=form, content_type="multipart/form-data")
    data = response.get_json()

    assert response.status_code == 200
    assert EXPECTED_KEYS <= set(data)              # the original keys are all still there
    assert data["explain_ms"] >= 0
    prefix = "data:image/png;base64,"
    assert data["heatmap_png"].startswith(prefix)
    picture = Image.open(io.BytesIO(base64.b64decode(data["heatmap_png"][len(prefix):])))
    assert picture.format == "PNG"
    assert picture.size == (config.IMG_SIZE, config.IMG_SIZE)
    assert picture.mode == "RGB"


def test_predict_with_explain_zero_has_no_heatmap(client):
    response = client.post(
        "/api/predict",
        data={"image": (io.BytesIO(make_image_bytes()), "item.png"), "explain": "0"},
        content_type="multipart/form-data",
    )
    assert set(response.get_json()) == EXPECTED_KEYS


def test_home_page_has_explanation_toggle(client):
    page = client.get("/").get_data(as_text=True)

    assert 'id="explain-toggle"' in page
    assert "Show what the model looked at" in page
    assert "Red areas influenced the prediction most" in page
