"""Build the browser-only version of DentalVision for any free static host.

Usage:
    python scripts/build_static_site.py

Creates dist/hf-static/ containing the web page, both models in ONNX format and the
ONNX Runtime Web files. It needs no server code, API key or other secret.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "artifacts/efficientnet/models/EfficientNetB0_trained.keras"
DEFAULT_VALIDATOR = ROOT / "artifacts/validator/validator.onnx"
DEFAULT_OUTPUT = ROOT / "dist/hf-static"

ORT_VERSION = "1.31.1"
ORT_URL = f"https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-{ORT_VERSION}.tgz"
ORT_SHA256 = "bdccdb9fbb9ab537247c0c734e9b1d2b1b338b4f2a09faa58f0dc1cfa27c312c"
# Package file -> name in vendor/. The bundle is renamed to .js so any static
# host serves it with a JavaScript content type.
ORT_FILES = {
    "package/dist/ort.wasm.bundle.min.mjs": "ort.bundle.min.js",
    "package/dist/ort-wasm-simd-threaded.wasm": "ort-wasm-simd-threaded.wasm",
}

SPACE_README = """---
title: DentalVision AI
emoji: 🦷
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
short_description: Educational dental image classifier
---

# DentalVision AI

An educational prototype that suggests which of five oral conditions a photo most
resembles: calculus, dental caries, gingivitis, hypodontia or mouth ulcer.

A first model rejects photos that do not show teeth or a mouth; a second one
(EfficientNetB0) classifies the rest. Both run entirely in your browser with ONNX
Runtime Web, so photos never leave your device. **Not a medical device and not a diagnosis.**
"""


def ort_package(cache_dir: Path) -> bytes:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / f"onnxruntime-web-{ORT_VERSION}.tgz"
    if not cached.exists():
        print(f"Downloading onnxruntime-web {ORT_VERSION}...")
        with urllib.request.urlopen(ORT_URL, timeout=120) as response:  # noqa: S310
            cached.write_bytes(response.read())
    data = cached.read_bytes()
    if hashlib.sha256(data).hexdigest() != ORT_SHA256:
        cached.unlink()
        raise SystemExit("onnxruntime-web download failed its checksum; run the script again.")
    return data


def build(model: Path, validator: Path, output: Path) -> None:
    if not validator.exists():
        raise SystemExit(f"{validator} is missing. Create it with scripts/train_validator.py.")
    onnx_path = model.with_suffix(".onnx")
    if not onnx_path.exists():
        sys.path.insert(0, str(ROOT / "scripts"))
        from export_onnx import export

        export(model, onnx_path)

    meta = json.loads(model.with_suffix(".meta.json").read_text(encoding="utf-8"))
    model_info = {key: meta[key] for key in ("model_name", "class_names", "image_size")}
    model_info["metrics"] = meta.get("metrics", {})
    model_info["test_samples"] = meta.get("test_samples")
    check = json.loads(validator.with_suffix(".meta.json").read_text(encoding="utf-8"))
    model_info["validator"] = {key: check[key] for key in ("image_size", "threshold")}

    if output.exists():
        shutil.rmtree(output)
    vendor = output / "vendor"
    vendor.mkdir(parents=True)

    for name in ("index.html", "classifier.js"):
        shutil.copy2(ROOT / "web" / name, output / name)
    shutil.copy2(onnx_path, output / "model.onnx")
    shutil.copy2(validator, output / "validator.onnx")
    (output / "model.json").write_text(json.dumps(model_info, indent=2), encoding="utf-8")
    (output / "README.md").write_text(SPACE_README, encoding="utf-8")

    archive = tarfile.open(fileobj=io.BytesIO(ort_package(ROOT / "dist/.cache")), mode="r:gz")
    for member, target in ORT_FILES.items():
        (vendor / target).write_bytes(archive.extractfile(member).read())

    total = sum(f.stat().st_size for f in output.rglob("*") if f.is_file())
    print(f"Built {output} ({total / 1e6:.1f} MB):")
    for f in sorted(output.rglob("*")):
        if f.is_file():
            print(f"  {f.relative_to(output).as_posix():40s} {f.stat().st_size / 1e6:6.1f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--validator", type=Path, default=DEFAULT_VALIDATOR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build(args.model, args.validator, args.output)


if __name__ == "__main__":
    main()
