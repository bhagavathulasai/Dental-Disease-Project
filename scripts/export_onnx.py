"""Convert a trained Keras model to ONNX so it can run in a web browser.

Usage:
    python scripts/export_onnx.py --model artifacts/efficientnet/models/EfficientNetB0_trained.keras

Writes <model>.onnx next to the .keras file and checks that both give the same
probabilities on a few dataset images. Needs: pip install tf2onnx onnx onnxruntime
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_MODEL = ROOT / "artifacts/efficientnet/models/EfficientNetB0_trained.keras"


def without_augmentation(model):
    """Drop the training-only augmentation block.

    It does nothing at prediction time, but its random-number ops cannot be
    converted to ONNX.
    """
    import keras

    names = [layer.name for layer in model.layers]
    if "augmentation" not in names:
        return model
    augmentation = model.get_layer("augmentation")
    return keras.Model(augmentation.output, model.output, name=model.name)


def export(model_path: Path, output: Path) -> None:
    import subprocess
    import tempfile

    import keras

    model = keras.models.load_model(model_path, compile=False)
    _, height, width, _ = model.input_shape
    model = without_augmentation(model)

    # Exporting to a SavedModel first freezes every weight into the graph.
    with tempfile.TemporaryDirectory() as tmp:
        saved_model = Path(tmp) / "saved_model"
        model.export(str(saved_model), format="tf_saved_model", verbose=False)
        subprocess.run(
            [
                sys.executable, "-m", "tf2onnx.convert",
                "--saved-model", str(saved_model),
                "--output", str(output),
                "--opset", "17",
            ],
            check=True,
        )
    print(f"Wrote {output} ({output.stat().st_size / 1e6:.1f} MB)")
    verify(model, output, (height, width))


def verify(model, onnx_path: Path, image_size: tuple[int, int]) -> None:
    import cv2
    import onnxruntime as ort
    from dentalvision.data_pipeline import preprocess_image

    images = sorted((ROOT / "Data set").rglob("*.jpg"))[::400][:8]
    batch = np.stack([preprocess_image(cv2.imread(str(p)), image_size) for p in images])
    batch = batch.astype("float32")

    expected = model(batch, training=False).numpy()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    actual = session.run(None, {input_name: batch})[0]

    difference = float(np.max(np.abs(expected - actual)))
    same_labels = bool((expected.argmax(1) == actual.argmax(1)).all())
    print(
        f"Checked {len(images)} images: max difference {difference:.2e}, "
        f"same labels: {same_labels}"
    )
    if difference > 1e-3 or not same_labels:
        raise SystemExit("ONNX output does not match the Keras model.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or args.model.with_suffix(".onnx")
    export(args.model, output)


if __name__ == "__main__":
    main()
