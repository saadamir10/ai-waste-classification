"""
Build the larger "combined" dataset from three public waste-image collections.

TrashNet alone has only 137 *trash* images, far below the 800-900 images per
class required for this project. This script merges three sources into one
balanced, de-duplicated dataset with the same six classes:

    Source        Licence             What the photos look like
    -----------   -----------------   ---------------------------------------------
    TrashNet      MIT                 single items on a plain white background
    RealWaste     CC BY 4.0           real items photographed at a landfill site
    Garbage-12    not stated          mixed photos, mostly collected from the web

Steps:
  1. Download each source into data/raw/ (skipped if it is already there).
  2. Map every source's own categories onto our six classes and drop the
     categories that do not fit (e.g. batteries, food, clothes).
  3. Remove exact and near-duplicate photos across ALL sources using a
     perceptual hash, so the same photo can never end up in both the training
     and the test set. Unreadable or corrupt files are skipped.
  4. Cap every class at COMBINED_CLASS_CAP images (config.py), sampling with the
     fixed seed and keeping each source's share of the class.
  5. Save the images (longer side at most 384 px, JPEG quality 90) to
     data/combined/<class>/<source>_<original name>.jpg
  6. Write a report to results/combined/dataset_stats.json and dataset_table.md.

Usage (run from the project root; needs about 1 GB of downloads the first time):
    python src/build_dataset.py
    python src/build_dataset.py --cap 1000      use a different per-class cap
"""

import argparse
import http.client
import json
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

# Make the project root (which holds config.py) importable when this file is
# run directly as a script, e.g. "python src/build_dataset.py".
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import imagehash
import numpy as np
from PIL import Image, ImageOps

import config

RAW_DIR = config.DATA_DIR / "raw"
OUTPUT_DIR = config.dataset_paths("combined")["images_dir"]
REPORT_DIR = config.dataset_paths("combined")["results_dir"]
STATS_PATH = REPORT_DIR / "dataset_stats.json"
TABLE_PATH = REPORT_DIR / "dataset_table.md"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
JPEG_QUALITY = 90
# Two images with different labels are only treated as the same photo if their
# 16x16 colour thumbnails differ by at most this much on average (0-255 scale).
# Re-saved copies of one photo differ by about 0-2; different objects that
# happen to share a pHash differ by 20 or more.
CONFLICT_MAX_PIXEL_DIFFERENCE = 8.0

# ---------------------------------------------------------------------------
# The three sources and how their categories map onto our six classes.
# A value of None means "not one of our classes: leave these images out".
# Category names are compared after normalise_name(), so "Miscellaneous_Trash",
# "miscellaneous trash" and "Miscellaneous Trash" all match.
# ---------------------------------------------------------------------------
TRASHNET_CLASSES = {name: name for name in config.CLASS_NAMES}

GARBAGE12_CLASSES = {
    "cardboard": "cardboard",
    "brown glass": "glass",
    "green glass": "glass",
    "white glass": "glass",
    "metal": "metal",
    "paper": "paper",
    "plastic": "plastic",
    "trash": "trash",
    "battery": None,
    "biological": None,
    "clothes": None,
    "shoes": None,
}

REALWASTE_CLASSES = {
    "cardboard": "cardboard",
    "glass": "glass",
    "metal": "metal",
    "paper": "paper",
    "plastic": "plastic",
    "miscellaneous trash": "trash",
    "food organics": None,
    "vegetation": None,
    "textile trash": None,
}

SOURCES = {
    "trashnet": {
        "title": "TrashNet (resized), Thung and Yang (2016)",
        "licence": "MIT",
        "url": "https://github.com/garythung/trashnet",
        "classes": TRASHNET_CLASSES,
    },
    "realwaste": {
        "title": "RealWaste, Single and Lim (2023)",
        "licence": "CC BY 4.0 (DOI 10.24432/C5SS4G)",
        "url": "https://archive.ics.uci.edu/dataset/908/realwaste "
               "(mirror: https://huggingface.co/datasets/shahzaibvohra/realwaste)",
        "classes": REALWASTE_CLASSES,
    },
    "garbage12": {
        "title": "Garbage Classification (12 classes), Hugging Face mirror",
        "licence": "not stated by the mirror",
        "url": "https://huggingface.co/datasets/UdaraChamidu/Garbage-Classification-with-12-classes",
        "classes": GARBAGE12_CLASSES,
    },
}
# When two sources contain the same photo, the copy from the earlier source is kept.
SOURCE_PRIORITY = ["trashnet", "realwaste", "garbage12"]

GARBAGE12_URL = (
    "https://huggingface.co/datasets/UdaraChamidu/Garbage-Classification-with-12-classes"
    "/resolve/main/garbage_classification.zip"
)
REALWASTE_REPO = "shahzaibvohra/realwaste"
REALWASTE_UCI_URL = "https://archive.ics.uci.edu/static/public/908/realwaste.zip"


@dataclass
class Record:
    """One image found in a source dataset."""

    source: str
    path: Path
    original_class: str
    label: str  # one of config.CLASS_NAMES
    phash: int = 0
    status: str = "found"  # found, unreadable, duplicate, conflict, kept, capped, selected


# ---------------------------------------------------------------------------
# Class mapping
# ---------------------------------------------------------------------------
def normalise_name(name: str) -> str:
    """Lower-case a category name and treat '_' and '-' as spaces."""
    return " ".join(re.sub(r"[_\-]+", " ", name).lower().split())


def map_class(source: str, original_class: str) -> str | None:
    """
    Translate a source's own category name into one of our six classes.

    Returns:
        The class name, or None if the category is deliberately left out.

    Raises:
        ValueError: if the category is unknown, so a change in a downloaded
            dataset is noticed instead of silently mislabelling images.
    """
    mapping = {normalise_name(k): v for k, v in SOURCES[source]["classes"].items()}
    key = normalise_name(original_class)
    if key not in mapping:
        raise ValueError(f"Unknown category {original_class!r} in source {source!r}")
    return mapping[key]


def category_of(image_path: Path, source_root: Path) -> str:
    """
    Find the source category of an image.

    Most datasets store each category in its own folder. The RealWaste mirror
    instead keeps all images in one folder and names them "<Category>_<n>.jpg",
    so in that case the category is read from the file name.
    """
    if image_path.parent.resolve() != source_root.resolve():
        return image_path.parent.name
    return re.sub(r"[_\s]*\d+$", "", image_path.stem)


# ---------------------------------------------------------------------------
# Downloading
# ---------------------------------------------------------------------------
def download_file(url: str, destination: Path, attempts: int = 8) -> None:
    """
    Download ``url`` to ``destination``, resuming after network drop-outs.

    The data is written to a ".part" file that is only renamed once complete,
    so an interrupted download is never mistaken for a finished one.
    """
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    for attempt in range(1, attempts + 1):
        done = partial.stat().st_size if partial.exists() else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status == 200:  # server ignored the Range header: start again
                    done = 0
                total = done + int(response.headers.get("Content-Length", 0))
                with open(partial, "ab" if done else "wb") as file:
                    while chunk := response.read(1024 * 1024):
                        file.write(chunk)
                        done += len(chunk)
                        if total:
                            print(f"\r  {destination.name}: {done / 1e6:7.1f} of "
                                  f"{total / 1e6:.1f} MB", end="", flush=True)
            print()
            partial.replace(destination)
            return
        except (urllib.error.URLError, http.client.HTTPException, OSError) as error:
            print(f"\n  Download interrupted ({error}); retry {attempt} of {attempts}")
            time.sleep(min(30, 2 * attempt))
    raise RuntimeError(f"Could not download {url}")


def extract_zip(zip_path: Path, target_dir: Path) -> None:
    """Extract ``zip_path`` into ``target_dir`` once (a marker file records success)."""
    marker = target_dir / ".extracted"
    if marker.exists():
        return
    print(f"Extracting {zip_path.name} ...")
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            name_parts = member.filename.split("/")
            if member.is_dir() or "__MACOSX" in name_parts or name_parts[-1].startswith("."):
                continue
            archive.extract(member, target_dir)  # extract() strips unsafe ".." paths
    marker.write_text("ok", encoding="utf-8")


def folder_size(folder: Path) -> int:
    """Total size in bytes of every file below ``folder``."""
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())


def prepare_sources() -> dict[str, dict]:
    """
    Make sure every source is on disk.

    Returns:
        For each source: the folder to search for images and the download size.
    """
    # TrashNet is the project's original dataset, handled by src/data.py.
    from src.data import ZIP_PATH as TRASHNET_ZIP, download_dataset

    trashnet_dir = download_dataset()

    garbage12_zip = RAW_DIR / "garbage_classification.zip"
    download_file(GARBAGE12_URL, garbage12_zip)
    garbage12_dir = RAW_DIR / "garbage12"
    extract_zip(garbage12_zip, garbage12_dir)

    # RealWaste: the official UCI archive is one resumable file and downloads much
    # faster than the Hugging Face mirror's 4,752 separate files, so it is tried
    # first; the mirror is the fallback if UCI is unavailable.
    realwaste_dir = RAW_DIR / "realwaste"
    realwaste_zip = RAW_DIR / "realwaste.zip"
    if not (realwaste_dir / ".extracted").exists():
        try:
            download_file(REALWASTE_UCI_URL, realwaste_zip)
            extract_zip(realwaste_zip, realwaste_dir)
        except (RuntimeError, zipfile.BadZipFile) as error:
            print(f"UCI download failed ({error}); using the Hugging Face mirror instead.")
            from huggingface_hub import snapshot_download

            snapshot_download(repo_id=REALWASTE_REPO, repo_type="dataset",
                              local_dir=str(realwaste_dir))
            (realwaste_dir / ".extracted").write_text("ok", encoding="utf-8")

    def size_of(path: Path) -> int:
        return path.stat().st_size if path.exists() else 0

    realwaste_bytes = size_of(realwaste_zip) or folder_size(realwaste_dir)
    return {
        "trashnet": {"root": trashnet_dir, "download_bytes": size_of(TRASHNET_ZIP)},
        "realwaste": {"root": realwaste_dir, "download_bytes": realwaste_bytes},
        "garbage12": {"root": garbage12_dir, "download_bytes": size_of(garbage12_zip)},
    }


# ---------------------------------------------------------------------------
# Listing, hashing and de-duplication
# ---------------------------------------------------------------------------
def find_image_root(folder: Path) -> Path:
    """
    Return the folder that directly holds the images or the category folders.

    Archives often wrap everything in extra folders (e.g. "realwaste-main/
    RealWaste/"), so single sub-folders are followed until something else appears.
    """
    while True:
        entries = [e for e in folder.iterdir() if not e.name.startswith(".")]
        sub_dirs = [e for e in entries if e.is_dir()]
        has_images = any(e.suffix.lower() in IMAGE_EXTENSIONS for e in entries if e.is_file())
        if len(sub_dirs) == 1 and not has_images:
            folder = sub_dirs[0]
        else:
            return folder


def list_source_images(source: str, folder: Path) -> tuple[list[Record], dict[str, int]]:
    """
    List every image of one source that maps to one of our classes.

    Returns:
        The records, and the number of images per left-out category.
    """
    root = find_image_root(folder)
    records, left_out = [], {}
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in IMAGE_EXTENSIONS or path.name.startswith("."):
            continue
        original = category_of(path, root)
        label = map_class(source, original)
        if label is None:
            left_out[original] = left_out.get(original, 0) + 1
        else:
            records.append(Record(source, path, original, label))
    return records, left_out


def image_fingerprint(path: Path) -> tuple[int, np.ndarray] | None:
    """
    Describe an image compactly so duplicates can be found, or None if it cannot be read.

    Returns:
        - a 64-bit perceptual hash (pHash). pHash shrinks the image to 32x32
          grey pixels and keeps the pattern of its lowest frequencies, so it
          hardly changes when a photo is resized, re-compressed or slightly
          re-coloured - unlike a normal file checksum;
        - a 16x16 colour thumbnail, used to double-check a match between two
          images that carry different labels (see find_duplicates).
    """
    try:
        with Image.open(path) as image:
            image.load()  # forces a full decode, so truncated files are caught here
            image = ImageOps.exif_transpose(image).convert("RGB")
            phash = int(str(imagehash.phash(image)), 16)
            thumbnail = np.asarray(image.resize((16, 16), Image.Resampling.BOX), dtype=np.float32)
            return phash, thumbnail
    except Exception:  # corrupt, truncated or not really an image
        return None


def hamming_distances(hash_value: int, others: np.ndarray) -> np.ndarray:
    """Number of differing bits between ``hash_value`` and each hash in ``others``."""
    return np.bitwise_count(others ^ np.uint64(hash_value))


def find_duplicates(
    hashes: list[int],
    labels: list[str],
    max_distance: int,
    thumbnails: np.ndarray | None = None,
    conflict_max_difference: float = CONFLICT_MAX_PIXEL_DIFFERENCE,
) -> list[str]:
    """
    Decide which images to keep, in order of priority (first = most preferred).

    Each image is compared with every image kept so far. Kept images whose
    hash is at most ``max_distance`` bits away count as matches:
      - a match with the SAME class: the new image is a (near-)duplicate and
        is removed. This also removes burst shots of the same object, which
        would otherwise leak between the training and test sets;
      - a match with a DIFFERENT class: if the colour thumbnails confirm it is
        really the same picture, the labels contradict each other, so the new
        image and the kept one are both marked "conflict" and removed.
        pHash alone can confuse two different small objects on the same plain
        background, so unconfirmed cross-class matches are kept as different photos.

    Args:
        hashes: 64-bit perceptual hashes, in priority order.
        labels: The class of each image.
        max_distance: Largest Hamming distance that counts as a match.
        thumbnails: Optional (n, 16, 16, 3) array of colour thumbnails. Without
            it, every cross-class match is treated as a conflict.
        conflict_max_difference: Largest mean absolute pixel difference (0-255)
            between thumbnails for a cross-class match to be confirmed.

    Returns:
        A status for every image: "kept", "duplicate" or "conflict".
    """
    status = ["kept"] * len(hashes)
    kept_hashes = np.zeros(len(hashes), dtype=np.uint64)
    kept_index = np.zeros(len(hashes), dtype=np.int64)
    n_kept = 0
    for i, hash_value in enumerate(hashes):
        matches = []
        if n_kept:
            distances = hamming_distances(hash_value, kept_hashes[:n_kept])
            matches = [int(kept_index[k]) for k in np.flatnonzero(distances <= max_distance)]

        if any(labels[j] == labels[i] for j in matches):
            status[i] = "duplicate"
            continue
        confirmed = [
            j for j in matches
            if thumbnails is None
            or np.abs(thumbnails[i] - thumbnails[j]).mean() <= conflict_max_difference
        ]
        if confirmed:
            status[i] = "conflict"
            for j in confirmed:
                status[j] = "conflict"
            continue
        kept_hashes[n_kept] = np.uint64(hash_value)
        kept_index[n_kept] = i
        n_kept += 1
    return status


# ---------------------------------------------------------------------------
# Balancing
# ---------------------------------------------------------------------------
def source_quotas(counts: dict[str, int], cap: int) -> dict[str, int]:
    """
    Share ``cap`` places between sources in proportion to how many images each has.

    Uses the largest-remainder method so the quotas add up to exactly ``cap``,
    and every source with images keeps at least one.
    """
    total = sum(counts.values())
    if total <= cap:
        return dict(counts)
    exact = {source: cap * n / total for source, n in counts.items()}
    quotas = {source: max(1 if counts[source] else 0, int(value)) for source, value in exact.items()}
    by_remainder = sorted(exact, key=lambda s: exact[s] - int(exact[s]), reverse=True)
    i = 0
    while sum(quotas.values()) < cap:
        source = by_remainder[i % len(by_remainder)]
        if quotas[source] < counts[source]:
            quotas[source] += 1
        i += 1
    while sum(quotas.values()) > cap:  # only possible after the "at least one" rule
        largest = max(quotas, key=quotas.get)
        quotas[largest] -= 1
    return quotas


def cap_class(records: list[Record], cap: int, seed: int = config.SEED) -> list[Record]:
    """Randomly keep at most ``cap`` records, keeping each source's share of the class."""
    if len(records) <= cap:
        return list(records)
    rng = np.random.default_rng(seed)
    by_source: dict[str, list[Record]] = {}
    for record in records:
        by_source.setdefault(record.source, []).append(record)
    quotas = source_quotas({s: len(r) for s, r in by_source.items()}, cap)
    chosen = []
    for source in sorted(by_source):  # fixed order, so the result is reproducible
        group = sorted(by_source[source], key=lambda r: str(r.path))
        picked = rng.choice(len(group), size=quotas[source], replace=False)
        chosen.extend(group[i] for i in sorted(picked))
    return chosen


# ---------------------------------------------------------------------------
# Writing the dataset and the report
# ---------------------------------------------------------------------------
def output_name(record: Record, used: set[str]) -> str:
    """File name "<source>_<original name>.jpg", made unique if two sources clash."""
    stem = re.sub(r"[^\w\-]+", "_", record.path.stem)
    name = f"{record.source}_{stem}.jpg"
    if name in used:
        folder = re.sub(r"[^\w\-]+", "_", record.path.parent.name)
        name = f"{record.source}_{folder}_{stem}.jpg"
    used.add(name)
    return name


def save_resized(source_path: Path, target_path: Path, long_side: int) -> None:
    """Save a copy as RGB JPEG whose longer side is at most ``long_side`` pixels."""
    with Image.open(source_path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((long_side, long_side), Image.Resampling.LANCZOS)  # never enlarges
        image.save(target_path, "JPEG", quality=JPEG_QUALITY)


def make_stats(records: list[Record], left_out: dict, sources: dict, cap: int) -> dict:
    """Count images per class and source at every stage of the build."""
    per_class = {}
    for name in config.CLASS_NAMES:
        rows = {}
        for source in SOURCE_PRIORITY:
            mine = [r for r in records if r.label == name and r.source == source]

            def count(*states: str) -> int:
                return sum(r.status in states for r in mine)

            rows[source] = {
                "found": len(mine),
                "unreadable": count("unreadable"),
                "duplicates_removed": count("duplicate"),
                "conflicts_removed": count("conflict"),
                "after_dedupe": count("selected", "capped"),
                "final": count("selected"),
            }
        totals = {key: sum(row[key] for row in rows.values()) for key in next(iter(rows.values()))}
        per_class[name] = {"sources": rows, "total": totals}

    grand = {key: sum(c["total"][key] for c in per_class.values())
             for key in next(iter(per_class.values()))["total"]}
    return {
        "class_cap": cap,
        "duplicate_rule": f"perceptual hash (pHash, 64 bits), Hamming distance "
                          f"<= {config.DUPLICATE_HASH_DISTANCE}, compared across all sources; "
                          f"matches between different classes count as label conflicts only "
                          f"if 16x16 colour thumbnails also agree (mean difference "
                          f"<= {CONFLICT_MAX_PIXEL_DIFFERENCE:g} of 255)",
        "source_priority": SOURCE_PRIORITY,
        "seed": config.SEED,
        "image_format": f"JPEG quality {JPEG_QUALITY}, longer side at most "
                        f"{config.COMBINED_IMAGE_LONG_SIDE} px",
        "per_class": per_class,
        "totals": grand,
        "left_out_categories": left_out,
        "sources": {
            name: {**{k: v for k, v in SOURCES[name].items() if k != "classes"},
                   "class_mapping": SOURCES[name]["classes"],
                   "download_mb": round(sources[name]["download_bytes"] / 1e6, 1)}
            for name in SOURCE_PRIORITY
        },
    }


def write_table(stats: dict, path: Path) -> None:
    """Write the build report as a Markdown table that can go straight into the report."""
    short = {"trashnet": "TrashNet", "realwaste": "RealWaste", "garbage12": "Garbage-12"}
    lines = [
        "# Combined dataset: images per class",
        "",
        f"Duplicates: {stats['duplicate_rule']}. Classes were capped at "
        f"{stats['class_cap']} images (seed {stats['seed']}), keeping each source's share.",
        "",
        "| Class | " + " | ".join(f"{short[s]} found" for s in SOURCE_PRIORITY)
        + " | Total found | Duplicates removed | Label conflicts removed | Unreadable "
          "| After de-duplication | **Final** |",
        "|---" * (len(SOURCE_PRIORITY) + 7) + "|",
    ]
    rows = list(stats["per_class"].items()) + [("**total**", {
        "sources": {s: {"found": sum(c["sources"][s]["found"] for c in stats["per_class"].values())}
                    for s in SOURCE_PRIORITY},
        "total": stats["totals"]})]
    for name, entry in rows:
        t = entry["total"]
        lines.append(
            f"| {name} | " + " | ".join(str(entry["sources"][s]["found"]) for s in SOURCE_PRIORITY)
            + f" | {t['found']} | {t['duplicates_removed']} | {t['conflicts_removed']} "
              f"| {t['unreadable']} | {t['after_dedupe']} | **{t['final']}** |"
        )

    lines += ["", "## Final images per class and source", "",
              "| Class | " + " | ".join(short[s] for s in SOURCE_PRIORITY) + " |",
              "|---" * (len(SOURCE_PRIORITY) + 1) + "|"]
    for name, entry in stats["per_class"].items():
        lines.append(f"| {name} | "
                     + " | ".join(str(entry["sources"][s]["final"]) for s in SOURCE_PRIORITY) + " |")

    lines += ["", "## Sources and licences", "",
              "| Source | Licence | Download size | Link |", "|---|---|---|---|"]
    for name in SOURCE_PRIORITY:
        info = stats["sources"][name]
        lines.append(f"| {info['title']} | {info['licence']} | {info['download_mb']} MB "
                     f"| {info['url']} |")
    lines += ["", "Left-out categories (not one of the six classes): "
              + "; ".join(f"{short[s]}: " + ", ".join(f"{k} ({v})" for k, v in d.items())
                          for s, d in stats["left_out_categories"].items() if d) + ".", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    """Download, merge, de-duplicate, balance and save the combined dataset."""
    parser = argparse.ArgumentParser(description="Build the combined, balanced waste dataset.")
    parser.add_argument("--cap", type=int, default=config.COMBINED_CLASS_CAP,
                        help="maximum images per class (default: %(default)s)")
    args = parser.parse_args(argv)

    print("Step 1: downloading sources (skipped if already present)")
    sources = prepare_sources()

    print("Step 2: listing images and mapping categories")
    records: list[Record] = []
    left_out = {}
    for source in SOURCE_PRIORITY:
        found, left_out[source] = list_source_images(source, sources[source]["root"])
        records.extend(found)
        print(f"  {source:<10} {len(found):>6} images used, "
              f"{sum(left_out[source].values()):>6} in left-out categories")

    print(f"Step 3: hashing {len(records)} images and removing duplicates")
    with ThreadPoolExecutor(max_workers=8) as pool:
        fingerprints = list(pool.map(image_fingerprint, [r.path for r in records]))
    readable, thumbnails = [], []
    for record, fingerprint in zip(records, fingerprints):
        if fingerprint is None:
            record.status = "unreadable"
        else:
            record.phash = fingerprint[0]
            thumbnails.append(fingerprint[1])
            readable.append(record)
    # Records are already in SOURCE_PRIORITY order, so earlier sources win.
    statuses = find_duplicates([r.phash for r in readable], [r.label for r in readable],
                               config.DUPLICATE_HASH_DISTANCE, np.stack(thumbnails))
    for record, status in zip(readable, statuses):
        record.status = status

    print(f"Step 4: capping each class at {args.cap} images")
    selected: list[Record] = []
    for name in config.CLASS_NAMES:
        kept = [r for r in records if r.label == name and r.status == "kept"]
        chosen = cap_class(kept, args.cap)
        chosen_ids = {id(r) for r in chosen}
        for record in kept:
            record.status = "selected" if id(record) in chosen_ids else "capped"
        selected.extend(chosen)

    print(f"Step 5: writing {len(selected)} images to {OUTPUT_DIR}")
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)  # always rebuild from scratch
    used_names: dict[str, set[str]] = {name: set() for name in config.CLASS_NAMES}
    jobs = []
    for record in selected:
        class_dir = OUTPUT_DIR / record.label
        class_dir.mkdir(parents=True, exist_ok=True)
        jobs.append((record.path, class_dir / output_name(record, used_names[record.label])))
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda job: save_resized(*job, config.COMBINED_IMAGE_LONG_SIDE), jobs))

    print("Step 6: writing the report")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stats = make_stats(records, left_out, sources, args.cap)
    STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    write_table(stats, TABLE_PATH)

    print(f"\n{'class':<10}{'found':>8}{'dupes':>8}{'conflict':>10}{'unread':>8}"
          f"{'deduped':>9}{'final':>8}")
    for name, entry in stats["per_class"].items():
        t = entry["total"]
        print(f"{name:<10}{t['found']:>8}{t['duplicates_removed']:>8}{t['conflicts_removed']:>10}"
              f"{t['unreadable']:>8}{t['after_dedupe']:>9}{t['final']:>8}")
    t = stats["totals"]
    print(f"{'total':<10}{t['found']:>8}{t['duplicates_removed']:>8}{t['conflicts_removed']:>10}"
          f"{t['unreadable']:>8}{t['after_dedupe']:>9}{t['final']:>8}")
    print(f"\nReport written to {STATS_PATH} and {TABLE_PATH}")


if __name__ == "__main__":
    main()
