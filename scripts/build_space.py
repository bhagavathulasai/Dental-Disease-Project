"""Build a minimal deployable bundle for a Hugging Face Space (Docker SDK).

The bundle contains only what the server needs: the API code, the trained model
and its metadata. No dataset, notebooks or local secrets. Upload it with:

    hf upload <your-username>/<space-name> dist/hf-space . --repo-type space

Usage:
    python scripts/build_space.py --model artifacts/efficientnet/models/EfficientNetB0_trained.keras
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["app.py", "another.py", "project_config.py", "requirements.txt", "Dockerfile"]
PACKAGES = ["api_app", "dentalvision"]
DEFAULT_MODEL = ROOT / "artifacts" / "efficientnet" / "models" / "EfficientNetB0_trained.keras"

SPACE_README = """---
title: DentalVision AI
emoji: 🦷
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8000
pinned: false
short_description: Educational oral-image classifier (not a diagnosis)
---

# DentalVision AI (educational demo)

Upload a photo of teeth and a model suggests which of five conditions it most
resembles: calculus, dental caries, gingivitis, hypodontia or mouth ulcer.

This is a student research prototype, **not a medical device and not a diagnosis**.
Uploaded photos are sent to Groq to check that they show teeth; do not upload
photos of identifiable patients.

Required Space secret: `GROQ_API_KEY`. Optional: `DENTALVISION_ACCESS_CODES`
(comma-separated codes visitors must enter), `RATE_LIMIT_PER_MINUTE`,
`RATE_LIMIT_PER_DAY`, `GLOBAL_DAILY_PREDICTION_LIMIT`.
"""

DOCKERIGNORE = """__pycache__
*.pyc
.env
.env.*
"""


def build(model_path: Path, out_dir: Path) -> None:
    if not model_path.exists():
        raise SystemExit(f"Model not found: {model_path}")
    meta_path = model_path.with_suffix(".meta.json")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    for name in FILES:
        shutil.copy2(ROOT / name, out_dir / name)
    for package in PACKAGES:
        shutil.copytree(
            ROOT / package,
            out_dir / package,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

    models_dir = out_dir / "models"
    models_dir.mkdir()
    shutil.copy2(model_path, models_dir / "model.keras")
    if meta_path.exists():
        shutil.copy2(meta_path, models_dir / "model.meta.json")
    else:
        print(f"Warning: no metadata file at {meta_path}; the app will use default labels.")

    (out_dir / "README.md").write_text(SPACE_README, encoding="utf-8")
    (out_dir / ".dockerignore").write_text(DOCKERIGNORE, encoding="utf-8")

    size_mb = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / 1024 / 1024
    print(f"Built {out_dir} ({size_mb:.1f} MB)")
    print("Next: hf upload <your-username>/<space-name> " f"{out_dir} . --repo-type space")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=ROOT / "dist" / "hf-space")
    args = parser.parse_args()
    build(args.model.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
