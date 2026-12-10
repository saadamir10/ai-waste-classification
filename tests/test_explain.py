"""
Tests for the Grad-CAM explanations in src/explain.py.

Two kinds of model are used:
  * a tiny stand-in model with one convolution layer, built in a second, so
    the behaviour of gradcam() can be checked quickly; and
  * the real architecture from src/model.py (with random weights, so nothing
    is downloaded), to prove that the nested MobileNetV2 base is handled.

Run with:  python -m pytest tests/test_explain.py
"""

import sys
from pathlib import Path

import keras
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.explain import choose_examples, find_target_layer, gradcam, overlay  # noqa: E402
from src.model import BASE_MODEL_NAME, build_model  # noqa: E402

SIZE = config.IMG_SIZE


def raw_images(n: int = 1) -> np.ndarray:
    """A batch of random raw RGB images with values 0-255."""
    rng = np.random.default_rng(config.SEED)
    return rng.uniform(0, 255, (n, SIZE, SIZE, 3)).astype("float32")


@pytest.fixture(scope="module")
def small_conv_model() -> keras.Model:
    """A tiny classifier with the same input and output contract as the real model."""
    keras.utils.set_random_seed(config.SEED)
    inputs = keras.Input(shape=(SIZE, SIZE, 3))
    x = keras.layers.Rescaling(1.0 / 127.5, offset=-1.0)(inputs)
    x = keras.layers.Conv2D(8, 3, strides=8, activation="relu", name="last_conv")(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    outputs = keras.layers.Dense(config.NUM_CLASSES, activation="softmax")(x)
    return keras.Model(inputs, outputs)


@pytest.fixture(scope="module")
def real_architecture() -> keras.Model:
    """The real waste classifier architecture (augmentation + nested MobileNetV2 base)."""
    return build_model(base_weights=None)


def test_finds_last_feature_map_layer(small_conv_model, real_architecture):
    assert find_target_layer(small_conv_model) == "last_conv"
    assert find_target_layer(real_architecture) == BASE_MODEL_NAME


def test_heatmap_shape_and_range(small_conv_model):
    heatmap = gradcam(small_conv_model, raw_images())

    assert heatmap.shape == (SIZE, SIZE)
    assert heatmap.dtype == np.float32
    assert heatmap.min() >= 0.0 and heatmap.max() <= 1.0


def test_heatmap_for_every_class_and_single_image(small_conv_model):
    image = raw_images()[0]  # (224, 224, 3), without a batch dimension
    for class_index in range(config.NUM_CLASSES):
        heatmap = gradcam(small_conv_model, image, class_index=class_index)
        assert heatmap.shape == (SIZE, SIZE)
        assert np.all((heatmap >= 0) & (heatmap <= 1))


def test_heatmap_with_nested_mobilenet_base(real_architecture):
    """The real model's nested base is explained, and the map is not blank."""
    heatmap = gradcam(real_architecture, raw_images())

    assert heatmap.shape == (SIZE, SIZE)
    assert heatmap.min() >= 0.0 and heatmap.max() <= 1.0
    assert heatmap.max() > 0.9  # normalised so the peak is (close to) 1 after enlarging
    assert heatmap.std() > 0  # not a uniform picture


def test_model_without_feature_map_is_rejected():
    inputs = keras.Input(shape=(4,))
    model = keras.Model(inputs, keras.layers.Dense(2, activation="softmax")(inputs))
    with pytest.raises(ValueError):
        find_target_layer(model)


def test_overlay_is_rgb_uint8():
    image = np.full((SIZE, SIZE, 3), 128, dtype=np.uint8)
    heatmap = np.zeros((SIZE, SIZE), dtype=np.float32)
    heatmap[:SIZE // 2] = 1.0  # top half "important"

    result = overlay(image, heatmap, alpha=0.4)

    assert result.shape == (SIZE, SIZE, 3)
    assert result.dtype == np.uint8
    top, bottom = result[10, 10], result[-10, 10]
    assert top[0] > top[2]        # hot areas are red ...
    assert bottom[2] > bottom[0]  # ... cold areas are blue
    assert np.array_equal(overlay(image, heatmap, alpha=0.0), image)


def test_choose_examples_mixes_correct_and_wrong():
    y_true = np.array([0, 1, 2, 3, 4, 5, 0, 1, 2, 3])
    y_pred = np.array([0, 1, 2, 3, 4, 5, 1, 2, 3, 4])
    confidence = np.linspace(0.5, 0.99, len(y_true))

    chosen = choose_examples(y_true, y_pred, confidence, n=8)

    correct, wrong = chosen[:4], chosen[4:]
    assert all(y_true[i] == y_pred[i] for i in correct)
    assert all(y_true[i] != y_pred[i] for i in wrong)
    assert len(set(y_true[correct])) == 4  # one per class
