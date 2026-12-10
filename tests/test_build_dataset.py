"""
Tests for src/build_dataset.py: mapping source categories onto our six classes,
finding duplicate photos and balancing the classes.

They use tiny generated images, so no download is needed.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageEnhance

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src import build_dataset as bd  # noqa: E402


# --------------------------------------------------------------- class mapping
@pytest.mark.parametrize("source, original, expected", [
    ("garbage12", "brown-glass", "glass"),
    ("garbage12", "green-glass", "glass"),
    ("garbage12", "white-glass", "glass"),
    ("garbage12", "cardboard", "cardboard"),
    ("garbage12", "trash", "trash"),
    ("garbage12", "battery", None),
    ("garbage12", "clothes", None),
    ("realwaste", "Miscellaneous Trash", "trash"),
    ("realwaste", "Miscellaneous_Trash", "trash"),
    ("realwaste", "Glass", "glass"),
    ("realwaste", "Food Organics", None),
    ("realwaste", "Vegetation", None),
    ("realwaste", "Textile Trash", None),
    ("trashnet", "paper", "paper"),
])
def test_map_class(source, original, expected):
    assert bd.map_class(source, original) == expected


def test_every_mapping_targets_a_real_class():
    for source in bd.SOURCES.values():
        for target in source["classes"].values():
            assert target is None or target in config.CLASS_NAMES
    # Every one of our classes is supplied by every source.
    for source in bd.SOURCES.values():
        assert set(config.CLASS_NAMES) <= set(source["classes"].values())


def test_unknown_category_is_an_error():
    with pytest.raises(ValueError):
        bd.map_class("garbage12", "furniture")


def test_category_from_folder_or_file_name(tmp_path):
    # Folder layout (TrashNet, Garbage-12, the UCI RealWaste zip).
    assert bd.category_of(tmp_path / "brown-glass" / "brown-glass12.jpg", tmp_path) == "brown-glass"
    # Flat layout of the RealWaste mirror: the category is in the file name.
    assert bd.category_of(tmp_path / "Miscellaneous Trash_17.jpg", tmp_path) == "Miscellaneous Trash"
    assert bd.category_of(tmp_path / "Cardboard_1.jpg", tmp_path) == "Cardboard"


# ------------------------------------------------------------- de-duplication
def make_photo(seed: int, size=(320, 240)) -> Image.Image:
    """A random, blurry 'photo' with large shapes, so pHash has structure to work with."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)
    return Image.fromarray(small).resize(size, Image.Resampling.BICUBIC)


def test_phash_matches_resized_and_recompressed_copies(tmp_path):
    original = make_photo(1)
    original.save(tmp_path / "a.png")
    # Same photo, smaller, brighter and saved as a low-quality JPEG.
    copy = ImageEnhance.Brightness(original.resize((200, 150))).enhance(1.1)
    copy.save(tmp_path / "b.jpg", quality=60)
    make_photo(2).save(tmp_path / "c.png")

    a, b, c = (bd.image_fingerprint(tmp_path / name)[0] for name in ("a.png", "b.jpg", "c.png"))
    assert bin(a ^ b).count("1") <= config.DUPLICATE_HASH_DISTANCE
    assert bin(a ^ c).count("1") > config.DUPLICATE_HASH_DISTANCE


def test_corrupt_image_is_reported_as_unreadable(tmp_path):
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"\xff\xd8\xff\xe0 this is not really a JPEG")
    assert bd.image_fingerprint(broken) is None


def test_find_duplicates_keeps_first_copy_and_flags_conflicts():
    h = 0b1011_0110_1110_0001 << 40
    hashes = [
        h,               # 0 kept
        h ^ 0b111,       # 1 three bits away, same class -> duplicate of 0
        ~h & (2**64 - 1),  # 2 completely different -> kept
        h ^ 0b11,        # 3 two bits away from 0 but a different class -> conflict
        h ^ (2**20 - 1),   # 4 twenty bits away -> kept
    ]
    labels = ["glass", "glass", "paper", "plastic", "glass"]
    status = bd.find_duplicates(hashes, labels, max_distance=4)
    assert status == ["conflict", "duplicate", "kept", "conflict", "kept"]


# ------------------------------------------------------------------ balancing
def test_source_quotas_are_proportional_and_sum_to_cap():
    quotas = bd.source_quotas({"trashnet": 137, "realwaste": 495, "garbage12": 697}, 1300)
    assert sum(quotas.values()) == 1300
    assert all(quotas[s] <= n for s, n in {"trashnet": 137, "realwaste": 495,
                                             "garbage12": 697}.items())
    assert quotas["trashnet"] in (134, 135)


def test_small_source_is_never_dropped():
    quotas = bd.source_quotas({"a": 5000, "b": 1}, 100)
    assert quotas["b"] == 1 and sum(quotas.values()) == 100


def test_cap_class_is_reproducible_and_keeps_all_when_under_cap():
    records = [bd.Record(src, Path(f"{src}/{i}.jpg"), "x", "glass")
               for src, n in (("trashnet", 50), ("garbage12", 150)) for i in range(n)]
    first = bd.cap_class(records, 100, seed=42)
    second = bd.cap_class(records, 100, seed=42)
    assert [r.path for r in first] == [r.path for r in second]
    assert len(first) == 100
    assert sum(r.source == "trashnet" for r in first) == 25
    assert len(bd.cap_class(records, 500)) == 200


def test_cross_class_match_needs_matching_thumbnails():
    h = 0xF0F0_F0F0_0000_FFFF
    labels = ["glass", "plastic", "plastic"]
    hashes = [h, h, h ^ 1]
    thumbnails = np.zeros((3, 16, 16, 3), dtype=np.float32)
    thumbnails[1] += 60  # same hash but clearly different colours: a different photo
    thumbnails[2] += 1   # same hash and practically the same picture
    status = bd.find_duplicates(hashes, labels, max_distance=4, thumbnails=thumbnails)
    # Image 1 is kept (not confirmed). Image 2 matches kept image 1 with the same
    # class, so it is a duplicate of it.
    assert status == ["kept", "kept", "duplicate"]

    thumbnails[1] = 2  # now image 1 really is the same picture as image 0
    status = bd.find_duplicates(hashes, labels, max_distance=4, thumbnails=thumbnails)
    assert status[0] == status[1] == "conflict"
