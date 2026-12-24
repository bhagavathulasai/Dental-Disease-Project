"""Train the "is this a photo of teeth or a mouth?" check that runs in the browser.

The disease model always picks one of its five conditions, even for a photo of a
car. This small second model runs first and rejects unrelated photos, so the
online version needs no API key and no server.

Usage:
    python scripts/train_validator.py --negatives <folder of ordinary photos> [<folder> ...]

Good sources of ordinary photos: COCO val2017 and Caltech-101. Writes
validator.keras, validator.onnx and validator.meta.json to artifacts/validator/.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SIZE = 224
SEED = 42
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read(path: Path) -> np.ndarray | None:
    # imdecode + fromfile also handles non-ASCII Windows paths.
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def distort(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random changes applied equally to dental and ordinary photos.

    The dental dataset contains rotated copies with black corners and heavily
    saturated copies. Giving ordinary photos the same look stops the model from
    using those artefacts as a shortcut for "teeth".
    """
    h, w = image.shape[:2]
    if rng.random() < 0.6:  # crop, so ordinary photos include close-ups too
        scale = rng.uniform(0.45, 1.0)
        ch, cw = max(8, int(h * scale)), max(8, int(w * scale))
        y, x = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
        image = image[y : y + ch, x : x + cw]
    image = cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.5:
        image = image[:, ::-1]
    if rng.random() < 0.5:
        matrix = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), rng.uniform(-45, 45), 1.0)
        image = cv2.warpAffine(image, matrix, (SIZE, SIZE))
    if rng.random() < 0.5:  # brightness and contrast, sometimes extreme
        image = cv2.convertScaleAbs(image, alpha=rng.uniform(0.6, 2.2), beta=rng.uniform(-40, 30))
    if rng.random() < 0.3:  # low-resolution or blurry source
        small = int(rng.integers(64, 160))
        image = cv2.resize(cv2.resize(image, (small, small)), (SIZE, SIZE))
    return image


def load(paths: list[Path], augment: bool, seed: int) -> np.ndarray:
    from dentalvision.data_pipeline import preprocess_image

    def one(item: tuple[int, Path]) -> np.ndarray | None:
        index, path = item
        image = read(path)
        if image is None:
            return None
        if augment:
            image = distort(image, np.random.default_rng([seed, index]))
        return preprocess_image(image, (SIZE, SIZE))

    with ThreadPoolExecutor(4) as pool:
        images = [im for im in pool.map(one, enumerate(paths)) if im is not None]
    return np.stack(images)


def features(backbone, paths: list[Path], augment: bool = False, seed: int = SEED) -> np.ndarray:
    chunks = [
        backbone.predict_on_batch(load(paths[i : i + 128], augment, seed + i))
        for i in range(0, len(paths), 128)
    ]
    return np.concatenate(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "Data set")
    parser.add_argument("--negatives", type=Path, nargs="+", required=True)
    parser.add_argument("--max-per-source", type=int, default=5000)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/validator")
    args = parser.parse_args()

    import hashlib

    import keras
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(SEED)
    unique = {}
    for path in sorted(args.dataset_dir.rglob("*")):
        if path.suffix.lower() in EXTENSIONS:
            unique.setdefault(hashlib.md5(path.read_bytes()).hexdigest(), path)  # noqa: S324
    dental = [list(unique.values())[i] for i in rng.permutation(len(unique))]

    ordinary: list[Path] = []
    for source in args.negatives:
        files = sorted(p for p in source.rglob("*") if p.suffix.lower() in EXTENSIONS)
        ordinary += [files[i] for i in rng.permutation(len(files))[: args.max_per_source]]
    ordinary = [ordinary[i] for i in rng.permutation(len(ordinary))]

    def split(items: list[Path]) -> tuple[list[Path], list[Path], list[Path]]:
        a, b = int(len(items) * 0.7), int(len(items) * 0.85)
        return items[:a], items[a:b], items[b:]

    d_train, d_val, d_test = split(dental)
    o_train, o_val, o_test = split(ordinary)
    print(f"Dental photos: {len(dental)}, ordinary photos: {len(ordinary)}", flush=True)

    inputs = keras.Input((SIZE, SIZE, 3), name="image")
    base = keras.applications.MobileNetV3Large(
        include_top=False, pooling="avg", input_shape=(SIZE, SIZE, 3), weights="imagenet"
    )
    pooled = base(keras.layers.Rescaling(255.0)(inputs), training=False)
    backbone = keras.Model(inputs, pooled)

    x, y = [], []
    for paths, label in ((d_train, 1), (o_train, 0)):
        for augment in (False, True):
            block = features(backbone, paths, augment)
            x.append(block)
            y.append(np.full(len(block), label))
    x, y = np.concatenate(x), np.concatenate(y)
    print(f"Training on {len(x)} feature vectors", flush=True)

    val = [(features(backbone, d_val), 1), (features(backbone, o_val), 0)]
    mean, std = x.mean(0), x.std(0) + 1e-3
    best = None
    for c in (0.0003, 0.001, 0.003, 0.01):
        clf = LogisticRegression(C=c, max_iter=500, class_weight="balanced")
        clf.fit((x - mean) / std, y)
        loss = sum(
            -np.log(np.clip(clf.predict_proba((f - mean) / std)[:, lab], 1e-7, 1)).mean()
            for f, lab in val
        )
        print(f"  C={c}: validation loss {loss:.4f}", flush=True)
        if best is None or loss < best[0]:
            best = (loss, clf)
    clf = best[1]

    # Fold the feature scaling into one dense layer.
    weights = (clf.coef_[0] / std).astype("float32")
    bias = np.float32(clf.intercept_[0] - float((clf.coef_[0] / std * mean).sum()))
    head = keras.layers.Dense(1, activation="sigmoid", name="is_dental")
    model = keras.Model(inputs, head(pooled), name="dental_validator")
    head.set_weights([weights[:, None], np.array([bias])])

    def scores(paths: list[Path]) -> np.ndarray:
        z = features(backbone, paths) @ weights + bias
        return 1 / (1 + np.exp(-z))

    threshold = 0.5
    dental_scores, ordinary_scores = scores(d_test), scores(o_test)
    metrics = {
        "dental_accepted": float((dental_scores >= threshold).mean()),
        "ordinary_rejected": float((ordinary_scores < threshold).mean()),
        "dental_test_images": len(dental_scores),
        "ordinary_test_images": len(ordinary_scores),
    }
    print(json.dumps(metrics, indent=2))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    keras_path = args.output_dir / "validator.keras"
    model.save(keras_path)
    meta = {
        "model_name": "MobileNetV3Large + logistic head",
        "image_size": [SIZE, SIZE],
        "threshold": threshold,
        "metrics": metrics,
    }
    (args.output_dir / "validator.meta.json").write_text(json.dumps(meta, indent=2), "utf-8")

    sys.path.insert(0, str(ROOT / "scripts"))
    from export_onnx import export

    export(keras_path, args.output_dir / "validator.onnx")


if __name__ == "__main__":
    main()
