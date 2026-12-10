"""
Tests for src/data.py: class order, file listing, the stratified split,
class weights and the tf.data input pipeline.

Most tests use a fake list of file names with TrashNet's real class sizes, so
they run in seconds and do not need the dataset to be downloaded.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src import data  # noqa: E402

# Images per class in the resized TrashNet dataset (2,527 in total).
TRASHNET_COUNTS = {
    "cardboard": 403, "glass": 501, "metal": 410, "paper": 594, "plastic": 482, "trash": 137,
}
TOTAL_IMAGES = sum(TRASHNET_COUNTS.values())


def fake_dataset() -> tuple[list[str], np.ndarray]:
    """File names and labels shaped exactly like TrashNet, without real images."""
    paths, labels = [], []
    for label, name in enumerate(config.CLASS_NAMES):
        for number in range(1, TRASHNET_COUNTS[name] + 1):
            paths.append(f"{name}/{name}{number}.jpg")
            labels.append(label)
    return paths, np.array(labels)


def save_test_image(path: Path, size: tuple[int, int] = (512, 384)) -> None:
    """Write a small random RGB JPEG to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.random.default_rng(0).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path)


@pytest.fixture(scope="module")
def splits() -> dict[str, data.Split]:
    return data.split_dataset(*fake_dataset())


def test_class_names_match_contract():
    assert config.CLASS_NAMES == ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
    assert config.CLASS_NAMES == sorted(config.CLASS_NAMES), "labels must be alphabetical"
    assert config.NUM_CLASSES == 6


def test_split_sizes_are_70_15_15(splits):
    sizes = {name: len(split.paths) for name, split in splits.items()}
    assert sum(sizes.values()) == TOTAL_IMAGES
    assert sizes["train"] / TOTAL_IMAGES == pytest.approx(0.70, abs=0.01)
    assert sizes["val"] / TOTAL_IMAGES == pytest.approx(0.15, abs=0.01)
    assert sizes["test"] / TOTAL_IMAGES == pytest.approx(0.15, abs=0.01)


def test_split_is_disjoint_and_complete(splits):
    train, val, test = (set(splits[name].paths) for name in ("train", "val", "test"))
    assert not train & val
    assert not train & test
    assert not val & test
    assert train | val | test == set(fake_dataset()[0])


def test_split_is_stratified(splits):
    _, all_labels = fake_dataset()
    overall_share = np.bincount(all_labels) / len(all_labels)
    for split in splits.values():
        share = np.bincount(split.labels, minlength=config.NUM_CLASSES) / len(split.labels)
        np.testing.assert_allclose(share, overall_share, atol=0.01)


def test_labels_stay_attached_to_their_files(splits):
    for split in splits.values():
        for path, label in zip(split.paths, split.labels):
            assert path.split("/")[0] == config.CLASS_NAMES[label]


def test_split_is_reproducible():
    first = data.split_dataset(*fake_dataset(), seed=config.SEED)
    second = data.split_dataset(*fake_dataset(), seed=config.SEED)
    for name in ("train", "val", "test"):
        assert first[name].paths == second[name].paths
        np.testing.assert_array_equal(first[name].labels, second[name].labels)

    different_seed = data.split_dataset(*fake_dataset(), seed=config.SEED + 1)
    assert different_seed["test"].paths != first["test"].paths


def test_list_image_files_assigns_labels_and_skips_junk(tmp_path):
    for name in config.CLASS_NAMES:
        save_test_image(tmp_path / name / f"{name}1.jpg", size=(40, 30))
        save_test_image(tmp_path / name / f"{name}2.jpg", size=(40, 30))
    # macOS metadata files that ship inside the TrashNet zip must be ignored.
    (tmp_path / "cardboard" / ".DS_Store").write_bytes(b"junk")
    (tmp_path / "glass" / "._glass1.jpg").write_bytes(b"junk")

    paths, labels = data.list_image_files(tmp_path)

    assert len(paths) == 2 * config.NUM_CLASSES
    assert labels.tolist() == [label for label in range(config.NUM_CLASSES) for _ in range(2)]
    assert all(not Path(path).name.startswith(".") for path in paths)


def test_pipeline_yields_raw_224_pixels(tmp_path):
    paths = []
    for index in range(3):
        path = tmp_path / f"image{index}.jpg"
        save_test_image(path)
        paths.append(str(path))
    split = data.Split(paths, np.array([0, 3, 5]))

    images, labels = next(iter(data.make_dataset(split, training=False, batch_size=3)))

    assert images.shape == (3, config.IMG_SIZE, config.IMG_SIZE, 3)
    assert images.dtype.name == "float32"
    assert float(images.numpy().min()) >= 0.0
    assert float(images.numpy().max()) <= 255.0
    assert float(images.numpy().max()) > 1.0, "pixels must not be pre-scaled"
    assert labels.numpy().tolist() == [0, 3, 5]


def test_class_weights_favour_rare_classes():
    _, labels = fake_dataset()
    weights = data.compute_class_weights(labels)
    counts = np.bincount(labels)

    assert sorted(weights) == list(range(config.NUM_CLASSES))
    assert max(weights, key=weights.get) == config.CLASS_NAMES.index("trash")
    assert min(weights, key=weights.get) == config.CLASS_NAMES.index("paper")
    # "Balanced" weighting gives every class the same total influence.
    for label, count in enumerate(counts):
        assert weights[label] * count == pytest.approx(len(labels) / config.NUM_CLASSES)


@pytest.mark.skipif(not data.is_dataset_extracted(), reason="TrashNet has not been downloaded")
def test_downloaded_dataset_has_expected_counts():
    _, labels = data.list_image_files()
    assert data.class_counts(labels) == TRASHNET_COUNTS
