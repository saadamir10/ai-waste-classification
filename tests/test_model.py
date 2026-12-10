"""
Tests for src/model.py: input/output contract, frozen layers, fine-tuning and
saving/reloading.

The MobileNetV2 base is built with ``base_weights=None`` (random weights) so
the tests do not need to download the ImageNet weights; the architecture is
identical either way.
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
from src.model import BASE_MODEL_NAME, build_model, unfreeze_for_finetuning  # noqa: E402


def raw_images(n: int) -> np.ndarray:
    """A batch of random raw RGB images with values 0-255, as the app would send."""
    rng = np.random.default_rng(config.SEED)
    return rng.uniform(0, 255, (n, config.IMG_SIZE, config.IMG_SIZE, 3)).astype("float32")


def all_layers(model: keras.Model) -> list[keras.layers.Layer]:
    """Every layer in the model, including those inside nested sub-models."""
    found = []
    for layer in model.layers:
        found.append(layer)
        if isinstance(layer, keras.Model):
            found.extend(all_layers(layer))
    return found


@pytest.fixture(scope="module")
def model() -> keras.Model:
    return build_model(base_weights=None)


def test_input_and_output_shapes(model):
    assert model.input_shape == (None, config.IMG_SIZE, config.IMG_SIZE, 3)
    assert model.output_shape == (None, config.NUM_CLASSES)


def test_single_raw_image_gives_probabilities(model):
    probabilities = model.predict(raw_images(1), verbose=0)
    assert probabilities.shape == (1, config.NUM_CLASSES)
    assert np.all(probabilities >= 0)
    assert probabilities.sum() == pytest.approx(1.0, abs=1e-5)


def test_augmentation_is_inactive_when_predicting(model):
    images = raw_images(2)
    np.testing.assert_allclose(model.predict(images, verbose=0),
                               model.predict(images, verbose=0), atol=1e-6)


def test_base_is_frozen_and_only_head_trains(model):
    assert not model.get_layer(BASE_MODEL_NAME).trainable
    # Only the final Dense layer's kernel and bias should be trainable.
    assert len(model.trainable_weights) == 2


def test_model_uses_no_lambda_layers(model):
    assert not any(isinstance(layer, keras.layers.Lambda) for layer in all_layers(model))


def test_save_and_load_round_trip(model, tmp_path):
    path = tmp_path / "waste_classifier.keras"
    model.save(path)
    reloaded = keras.models.load_model(path)  # no custom_objects needed

    images = raw_images(2)
    np.testing.assert_allclose(model.predict(images, verbose=0),
                               reloaded.predict(images, verbose=0), atol=1e-6)


def test_unfreeze_for_finetuning_keeps_batchnorm_frozen():
    model = build_model(base_weights=None)
    n_top = 30
    n_unfrozen = unfreeze_for_finetuning(model, n_top)

    base_layers = model.get_layer(BASE_MODEL_NAME).layers
    lower, top = base_layers[:-n_top], base_layers[-n_top:]
    is_batch_norm = [isinstance(layer, keras.layers.BatchNormalization) for layer in top]

    assert not any(layer.trainable for layer in lower)
    assert not any(layer.trainable for layer, bn in zip(top, is_batch_norm) if bn)
    assert all(layer.trainable for layer, bn in zip(top, is_batch_norm) if not bn)
    assert n_unfrozen == is_batch_norm.count(False)
    assert len(model.trainable_weights) > 2
