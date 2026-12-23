from __future__ import annotations

import hashlib
import logging
import os
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

from .config import DATASET_CLASS_MAPPING

logger = logging.getLogger("dentalvision.data")

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def decode_image_bytes(data: bytes) -> np.ndarray | None:
    """Decode encoded image bytes (JPEG/PNG/...) into a BGR uint8 array, or None."""
    if not data:
        return None
    buffer = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def preprocess_image(image_bgr: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    """Convert a BGR uint8 image into the model input format.

    This is the single preprocessing definition shared by training and inference:
    RGB channel order, resized to ``image_size`` (width, height), float32 in [0, 1].
    Backbone-specific scaling happens inside the model itself.
    """
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, image_size, interpolation=cv2.INTER_AREA)
    return image.astype(np.float32) / 255.0


def list_dataset_classes(dataset_dir: str | os.PathLike[str]) -> list[str]:
    dataset_path = Path(dataset_dir)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_path}")

    class_dirs = sorted(
        [p for p in dataset_path.iterdir() if p.is_dir()],
        key=lambda p: p.name.lower(),
    )
    return [p.name for p in class_dirs]


def normalize_class_name(folder_name: str) -> str:
    folder_name = folder_name.strip()
    if folder_name in DATASET_CLASS_MAPPING:
        return DATASET_CLASS_MAPPING[folder_name]
    return folder_name


def _list_class_files(folder_path: Path) -> list[Path]:
    return sorted(
        [p for p in folder_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS],
        key=lambda p: p.name.lower(),
    )


def scan_dataset(
    dataset_dir: str | os.PathLike[str],
    limit_per_class: int | None = None,
    deduplicate: bool = True,
) -> tuple[dict[str, list[Path]], dict[str, object]]:
    """Return {canonical class name: files} plus statistics about what was dropped.

    With ``deduplicate`` (the default), byte-identical copies are collapsed to one
    file, and images that appear under more than one class are dropped entirely
    because their label is contradictory. Without this, copies of the same photo
    land in both the train and test splits and inflate the reported accuracy.
    """
    dataset_path = Path(dataset_dir)
    class_dirs = list_dataset_classes(dataset_path)
    if not class_dirs:
        raise ValueError(f"No valid class folders found in {dataset_path}")

    per_class_files = {folder: _list_class_files(dataset_path / folder) for folder in class_dirs}
    total_files = sum(len(files) for files in per_class_files.values())

    stats: dict[str, object] = {"total_files": total_files, "deduplicated": deduplicate}
    selected: dict[str, list[Path]] = {}

    if deduplicate:
        hash_to_entries: dict[str, list[tuple[str, Path]]] = defaultdict(list)
        for folder, files in per_class_files.items():
            for path in files:
                digest = hashlib.md5(path.read_bytes()).hexdigest()  # noqa: S324 - not security
                hash_to_entries[digest].append((folder, path))

        conflicting: Counter[str] = Counter()
        kept: dict[str, list[Path]] = defaultdict(list)
        for entries in hash_to_entries.values():
            folders = {folder for folder, _ in entries}
            if len(folders) > 1:
                for folder in folders:
                    conflicting[normalize_class_name(folder)] += 1
                continue
            folder, path = min(entries, key=lambda item: item[1].name.lower())
            kept[folder].append(path)

        for folder in class_dirs:
            selected[folder] = sorted(kept.get(folder, []), key=lambda p: p.name.lower())

        stats["unique_images"] = len(hash_to_entries)
        stats["duplicate_copies_removed"] = total_files - len(hash_to_entries)
        stats["conflicting_label_images_removed"] = sum(
            1 for entries in hash_to_entries.values() if len({f for f, _ in entries}) > 1
        )
        stats["conflicting_by_class"] = dict(conflicting)
    else:
        selected = per_class_files

    result: dict[str, list[Path]] = {}
    for folder in class_dirs:
        files = selected.get(folder, [])
        if limit_per_class is not None:
            files = files[:limit_per_class]
        if files:
            result[normalize_class_name(folder)] = files

    stats["images_per_class"] = {name: len(files) for name, files in result.items()}
    return result, stats


def load_image_dataset(
    dataset_dir: str | os.PathLike[str],
    image_size: tuple[int, int] = (128, 128),
    limit_per_class: int | None = None,
    deduplicate: bool = True,
    return_stats: bool = False,
):
    """Load images as RGB float32 arrays in [0, 1].

    Returns ``(x, y, class_names)``, or ``(x, y, class_names, stats)`` when
    ``return_stats`` is true.
    """
    files_by_class, stats = scan_dataset(dataset_dir, limit_per_class, deduplicate)

    images: list[np.ndarray] = []
    labels: list[int] = []
    ordered_names: list[str] = []
    unreadable = 0

    for class_name, files in files_by_class.items():
        class_index = len(ordered_names)
        loaded_any = False
        for image_file in files:
            image = cv2.imread(str(image_file), cv2.IMREAD_COLOR)
            if image is None:
                unreadable += 1
                continue
            images.append(preprocess_image(image, image_size))
            labels.append(class_index)
            loaded_any = True
        if loaded_any:
            ordered_names.append(class_name)

    if not images:
        raise ValueError(f"No valid images were loaded from {dataset_dir}")

    stats["unreadable_files"] = unreadable
    logger.info("Dataset loaded: %s", stats)
    x = np.array(images, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)
    if return_stats:
        return x, y, ordered_names, stats
    return x, y, ordered_names


def stratified_split_data(
    x: np.ndarray,
    y: np.ndarray,
    test_ratio: float,
    validation_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio must be between 0 and 1")
    if not 0 < validation_ratio < 1:
        raise ValueError("validation_ratio must be between 0 and 1")

    unique_classes = np.unique(y)
    if len(unique_classes) < 2:
        raise ValueError("At least two classes are required to perform stratified splitting.")

    min_required_total = len(unique_classes) * 3
    if len(y) < min_required_total:
        raise ValueError(
            f"Not enough samples for a stable train/validation/test split: "
            f"{len(y)} samples across {len(unique_classes)} classes. Use a larger "
            "dataset or a smaller limit-per-class for smoke tests."
        )

    class_counts = np.bincount(y)
    if np.min(class_counts[class_counts > 0]) < 3:
        raise ValueError(
            "Each class must contain at least 3 samples to support a valid "
            "stratified train/validation/test split. Lower the limit-per-class "
            "or use a larger dataset."
        )

    if len(y) * test_ratio < len(unique_classes):
        raise ValueError(
            f"The requested test ratio ({test_ratio}) is too small to retain all "
            f"classes in the test split for {len(unique_classes)} classes. "
            "Increase the sample count or use a larger test ratio."
        )

    if len(y) * validation_ratio < len(unique_classes):
        raise ValueError(
            f"The requested validation ratio ({validation_ratio}) is too small to "
            f"retain all classes in the validation split for {len(unique_classes)} "
            "classes. Increase the sample count or use a larger validation ratio."
        )

    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
    train_index, test_index = next(sss.split(x, y))
    x_train, x_test = x[train_index], x[test_index]
    y_train, y_test = y[train_index], y[test_index]

    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=validation_ratio, random_state=seed)
    val_train_index, val_index = next(sss_val.split(x_train, y_train))
    x_train_final, x_validation = x_train[val_train_index], x_train[val_index]
    y_train_final, y_validation = y_train[val_train_index], y_train[val_index]

    return x_train_final, y_train_final, x_validation, y_validation, x_test, y_test


def compute_class_distribution(y: np.ndarray, class_names: list[str]) -> dict[str, int]:
    counts = Counter(int(i) for i in y)
    return {class_names[index]: counts.get(index, 0) for index in range(len(class_names))}


def dataset_summary(
    dataset_dir: str | os.PathLike[str], class_names: list[str] | None = None
) -> dict[str, int]:
    dataset_path = Path(dataset_dir)
    summaries: dict[str, int] = {}

    class_dirs = sorted(dataset_path.iterdir(), key=lambda p: p.name.lower())
    for index, class_dir in enumerate(class_dirs):
        if not class_dir.is_dir():
            continue
        count = sum(
            1
            for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}
        )
        key = class_names[index] if class_names and index < len(class_names) else class_dir.name
        summaries[key] = count
    return summaries
