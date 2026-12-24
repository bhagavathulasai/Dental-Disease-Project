# DentalVision AI

An educational prototype that classifies photos of teeth and the mouth into
five conditions: **Calculus, Dental Caries, Gingivitis, Hypodontia and Mouth
Ulcer**. It includes a training pipeline, a FastAPI server, and an upload web
page with probability bars.

> This is a student research project, **not a medical device and not a
> diagnosis**. Do not use it for health decisions.

## How it works

1. **Training** (`train_pipeline.py`): reads the labelled images in `Data set/`,
   removes duplicates and contradictory labels, and fine-tunes an ImageNet
   EfficientNetB0. Writes the model, its metrics and a Grad-CAM heatmap to
   `artifacts/<run>/`.
2. **Serving** (`app.py` → `api_app/`): a visitor uploads a photo. The server:
   - checks the file type and size and that the image decodes;
   - asks a Groq vision model whether the photo shows teeth, rejecting
     anything else (metadata is stripped before sending);
   - runs the model and returns the most likely condition, a confidence score,
     all five probabilities, and a low-confidence flag.

**Input:** one JPG/PNG photo of the mouth or teeth (up to 10 MB).
**Output:** the predicted condition, its confidence, the probability of each
of the five classes, and a warning when the model is unsure (below 60%).

## Project layout

| Path | What it is |
| --- | --- |
| `app.py` | Starts the web server (`python app.py`). |
| `api_app/` | FastAPI app: routes (`main.py`), settings (`config.py`), access codes and rate limits (`security.py`), model loading and prediction (`services/`), optional database (`db/`), upload page (`static/index.html`). |
| `another.py` | Groq "is this a teeth photo?" check. |
| `dentalvision/` | Image loading and preprocessing, model architectures, metrics and Grad-CAM, shared by training and serving. |
| `train_pipeline.py` | Trains and evaluates a model. |
| `project_config.py` | Default paths and model lookup. |
| `Data set/` | Training images, one folder per class. |
| `artifacts/efficientnet/` | Metrics, Grad-CAM image and model metadata from the current model. The `.keras` model file itself is not in Git. |
| `Source code.ipynb` | The original exploratory notebook; `train_pipeline.py` replaces it. |
| `web/` | Browser-only version of the page for the free online demo; the model runs in the visitor's browser. |
| `scripts/build_static_site.py` | Builds `dist/hf-static/`, the folder you upload to any free static host. |
| `scripts/train_validator.py` | Trains the small "is this teeth or a mouth?" model used by the browser version. |
| `scripts/export_onnx.py` | Converts the `.keras` model to `.onnx` for the browser and checks both give the same results. |
| `scripts/build_space.py` | Builds a Docker bundle of the full server (for paid or other hosts). |
| `tests/` | Automated tests. |
| `Dockerfile`, `docker-compose.yml` | Container setup. |
| `alembic/`, `alembic.ini` | Database migrations (only if you use PostgreSQL). |
| `.env.example` | All settings with comments; copy to `.env`. |

## Current model results

EfficientNetB0 at 128×128, trained on 3,333 unique images and evaluated on
**667 held-out test images** (`artifacts/efficientnet/`):

| Class | Precision | Recall | F1 | Test images |
| --- | --- | --- | --- | --- |
| Calculus | 0.96 | 0.91 | 0.94 | 90 |
| Dental Caries | 0.94 | 0.76 | 0.84 | 38 |
| Gingivitis | 0.95 | 0.98 | 0.96 | 247 |
| Hypodontia | 0.97 | 0.98 | 0.98 | 243 |
| Mouth Ulcer | 0.94 | 0.96 | 0.95 | 49 |
| **Overall** | **accuracy 95.7%** | | **macro F1 93.3%** | 667 |

### About the dataset

`Data set/` holds 5,381 files but only **3,726 distinct images**: many are exact
copies, and **393 images appear under two different labels** (mostly Calculus
and Gingivitis). The pipeline keeps one copy of each image and drops the
contradictory ones, so no test image has a copy in training. All test images
come from the same source as the training images, so expect lower accuracy on
photos from other cameras or clinics. Caries is the weakest class: it has the
fewest images.

## Run it locally

Requires Python 3.11. From the project root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
Copy-Item .env.example .env      # then put your own GROQ_API_KEY in .env
```

If your environment previously had `opencv-python` installed, remove it, since
it conflicts with the headless build: `python -m pip uninstall opencv-python`.

Point `.env` at a trained model:

```env
DENTALVISION_MODEL_PATH=./artifacts/efficientnet/models/EfficientNetB0_trained.keras
```

Model files (`.keras`) are not in Git. Train one (below) or get the file from
the project owner, together with its `.meta.json`.

Start the server and open <http://localhost:8000>:

```powershell
python app.py
```

| URL | What it is |
| --- | --- |
| `/` | Upload page |
| `/docs` | Interactive API documentation |
| `/api/v1/health` | Status: model loaded, Groq configured, access code required |
| `/api/v1/models` | Model architecture, labels and test accuracy |
| `POST /api/v1/predictions` | Upload an image (`file` form field; `X-Access-Code` header if codes are set) |
| `GET /api/v1/predictions/{id}` | Fetch one result |
| `GET /api/v1/predictions` | All results since startup (needs an access code outside development) |

Predictions are kept in memory and cleared on restart. Uploaded photos are not
saved unless `DENTALVISION_KEEP_UPLOADS=1`.

## Train a model

```powershell
python train_pipeline.py --dataset-dir "Data set" --output-dir artifacts\efficientnet `
  --model-dir artifacts\efficientnet\models --model-name EfficientNetB0 `
  --epochs 25 --fine-tune-epochs 15 --fine-tune-layers 60 --patience 5
```

This takes about 25 minutes on an 8-thread CPU. Other choices for
`--model-name` are `MobileNet`, `ResNet50` and `Improved_CNN`. Outputs:

- `models/<name>_trained.keras` and `<name>_trained.meta.json` (labels, input
  size, accuracy; the API reads this file to show labels and accuracy)
- `metrics/<name>_metrics.json`: per-class metrics, confusion matrix,
  calibration
- `gradcam/<name>_overlay.png`: the image regions the model relied on

## Put it online (free Hugging Face Static Space)

A **Space** is one hosted web app on Hugging Face, with its own public link
such as `https://<username>-dentalvision.hf.space`. Free accounts can only
create **Static** Spaces, which host web pages but cannot run Python. So the
online version is a browser-only copy of the app (`web/`): the model is
converted to ONNX and runs inside the visitor's browser with ONNX Runtime Web.

| | Online (Static Space) | Full server (`python app.py` or Docker) |
| --- | --- | --- |
| Where the model runs | Visitor's browser | Server |
| Photo leaves the device | No | Yes, to the server and to Groq |
| "Is this a teeth photo?" check | Yes, with a small built-in model (no API key) | Yes, with Groq (key stays in `.env`) |
| Access codes and rate limits | Not needed | Yes |
| Cost | Free, never sleeps | Needs a host with at least 1 GB RAM |

The browser version gives the same results as the Python model: it was checked
on 16 dataset images in Microsoft Edge (same label every time, probabilities
within 0.005), at about 50 ms per image.

### Step 1: Build the site folder

In VS Code's terminal, from the project folder:

```powershell
.\.venv\Scripts\Activate.ps1
python scripts/build_static_site.py
```

This creates `dist/hf-static/` (about 45 MB) with 8 files:

| File | What it is |
| --- | --- |
| `index.html`, `classifier.js` | The page and the code that runs the model |
| `model.onnx` | The trained model in browser format (made from the `.keras` file) |
| `validator.onnx` | The model that rejects photos not showing teeth or a mouth |
| `model.json` | Class names, image sizes, check threshold and test results |
| `vendor/ort.bundle.min.js`, `vendor/ort-wasm-simd-threaded.wasm` | ONNX Runtime Web, which runs the model |
| `README.md` | Settings Hugging Face reads (the `sdk: static` header) |

To check it on your computer first, run
`python -m http.server 8080 --directory dist/hf-static` and open
<http://localhost:8080>. Opening `index.html` by double-clicking does not work,
since browsers block loading the model from a plain file.

### Step 2: Create the Space

1. Go to <https://huggingface.co/join> and create a free account. Confirm your
   email address.
2. Click your profile picture (top right) → **New Space**, or open
   <https://huggingface.co/new-space>.
3. Fill in the form:
   - **Space name:** `dentalvision` (lowercase, no spaces).
   - **Short description:** `Educational dental image classifier`.
   - **License:** leave empty, or choose `mit`.
   - **Space SDK:** **Static**, then the **Blank** template.
   - **Visibility:** **Public**, so anyone with the link can open it.
4. Click **Create Space**. You now have an empty Space with a placeholder page.

### Step 3: Upload the files

**Option 1, in the browser (easiest):**

1. In the Space, open the **Files** tab.
2. Click **+ Contribute** → **Upload files**.
3. Open `dist\hf-static` in File Explorer, select **everything inside it**
   (`index.html`, `classifier.js`, `model.json`, `model.onnx`, `validator.onnx`,
   `README.md` and the `vendor` folder), and drag them onto the upload area. Upload the
   contents, not the `hf-static` folder itself. When asked whether to replace
   the existing `README.md` and `index.html`, say yes.
4. Write a commit message such as `Add DentalVision app` and click
   **Commit changes to main**.
5. Check the file list: `vendor/` must contain its 2 files. If the browser
   uploaded the vendor files without the folder, delete them, then use
   **Upload files** again from inside the Space's `vendor` folder, or use
   Option 2.

**Option 2, from the terminal:**

1. Create a token at <https://huggingface.co/settings/tokens> → **Create new
   token** → type **Write** → copy it.
2. Run:

   ```powershell
   python -m pip install -U huggingface_hub
   hf auth login        # paste the token when asked; answer "n" to git credential
   hf upload <your-username>/dentalvision dist/hf-static . --repo-type space
   ```

### Step 4: Open and test it

Open the **App** tab, or `https://<your-username>-dentalvision.hf.space`. Wait
for "Model ready" (the first visit downloads about 45 MB), tick the box, choose
a photo from `Data set/` and click **Analyse image**. Also try it on your phone.

If the page says the model could not be loaded, check that every file from
`dist/hf-static` is in the Space with the same folder layout, especially
`vendor/`.

**To update after retraining:** run `python scripts/build_static_site.py`
again; it converts the new `.keras` file automatically if no `.onnx` exists
(delete the old `.onnx` first). Then upload the files again.

### Running the full server on another host

The FastAPI server with the Groq check needs a host that runs Docker and has
at least 1 GB RAM. `python scripts/build_space.py` builds a Docker bundle in
`dist/hf-space/` (works on a paid Hugging Face Docker Space). On other hosts,
put the model somewhere downloadable and set `DENTALVISION_MODEL_URL` (and
optionally `DENTALVISION_MODEL_SHA256`). Keep `GROQ_API_KEY` in the host's
secret settings, never in the repository.

**Groq free-tier limits:** about **100 image checks per day and 4 per minute**
across all visitors. The default rate limits (3 per visitor per minute, 20 per
visitor per day, 90 in total per day) stay under this. Upgrade the plan, or set
`IMAGE_VALIDATION=off`, for heavier use. If every upload fails with "image
check service is temporarily unavailable", Groq has probably retired the
model: set `GROQ_VISION_MODEL` to a current one from
<https://console.groq.com/docs/models>.

### Local Docker

```powershell
Copy-Item artifacts\efficientnet\models\EfficientNetB0_trained.keras .\models\model.keras
Copy-Item artifacts\efficientnet\models\EfficientNetB0_trained.meta.json .\models\model.meta.json
docker compose up --build
```

Open <http://localhost:8000>. Stop with `docker compose down`; adding `-v`
also deletes the PostgreSQL volume.

## Security and privacy

| Protection | Setting |
| --- | --- |
| Optional access codes (the page asks for one) | `DENTALVISION_ACCESS_CODES` |
| Per-visitor limits per minute and per day | `RATE_LIMIT_PER_MINUTE`, `RATE_LIMIT_PER_DAY` |
| Global daily cap, which bounds Groq usage | `GLOBAL_DAILY_PREDICTION_LIMIT` |
| File type, size and decoding checked before any Groq call | always on |
| Uploads processed in memory, not saved | `DENTALVISION_KEEP_UPLOADS=0` (default) |
| Location and camera metadata stripped before sending to Groq | always on |
| Consent checkbox and "not a diagnosis" notice on the page | always on |
| Listing all predictions needs an access code in production | `ENVIRONMENT=production` |
| Container runs as a non-root user | Dockerfile |

Limits and prediction history are kept in memory, which suits a single-server
demo.

## Configuration

All settings are environment variables; `.env.example` lists every one with
comments. The main ones:

| Variable | Purpose |
| --- | --- |
| `GROQ_API_KEY` | Required for the teeth check. Keep it in `.env` or host secrets only. |
| `GROQ_VISION_MODEL` | Override the Groq model if the default is retired. |
| `IMAGE_VALIDATION` | `groq` (default) or `off`. |
| `DENTALVISION_MODEL_PATH` / `DENTALVISION_MODEL_URL` | Model file, or a URL to download it from at startup. |
| `DENTALVISION_ACCESS_CODES` | Comma-separated codes visitors must enter. Empty = open. |
| `RATE_LIMIT_PER_MINUTE`, `RATE_LIMIT_PER_DAY`, `GLOBAL_DAILY_PREDICTION_LIMIT` | Abuse and cost limits (defaults 3, 20, 90). |
| `ENVIRONMENT` | `development` locally; the Docker image uses `production`. |
| `DATABASE_URL` | Optional PostgreSQL; predictions work without it. |

## Checks

```powershell
python -m ruff check .
python -m pytest -q
```

CI runs both on every push (`.github/workflows/ci.yml`).

## Limitations

- Educational prototype; not tested on real-world or clinical photos.
- The server version sends uploads to Groq for the teeth check, so don't upload
  identifiable patient photos.
- The online (browser) version's teeth check is a small model and can be wrong
  in both directions, for example on drawings, dental models or faces.
- Accuracy is measured on images from the same dataset it was trained on.
