# LDWLE: Self-Supervised Driven Low-Light Object Detection Framework

A clean, portable, reproducible PyTorch implementation of **Low-Light Detection with Zero-DCE-Inspired Enhancement (`ZeroDCE` + `MobileNetV3-Large SSDLite320`)** on the 12-class **ExDark** dataset.

> **Research Integrity Note:** This project is inspired by *Shen et al. (Complex & Intelligent Systems, 2025)* and *Zero-DCE (Guo et al., CVPR 2020)*, **not** an exact reproduction of either paper's full architecture. See [RESEARCH_COMPARISON.md](RESEARCH_COMPARISON.md) for the precise architectural comparison and supervisor Q&A.

---

## Project Structure

```
LDWLE_Project/
├── README.md                  # Setup, training, evaluation, API, and results documentation
├── RESEARCH_COMPARISON.md     # Detailed comparison vs. published LDWLE paper + Q&A
├── requirements.txt           # Python dependencies
├── config.yaml                # Central configuration (paths, hyperparameters, Experiments A-D)
├── ldwlef.ipynb               # Self-contained Jupyter / Kaggle / Google Colab notebook
├── train.py                   # CLI for fresh training, resumption, or evaluation
├── evaluate.py                # CLI for TorchMetrics mAP + per-class + raw-vs-enhanced evaluation
├── infer.py                   # CLI for inference & 4-panel visual comparisons
├── run_experiments.py         # Controlled experiment suite runner (A, B, C, D)
├── app.py                     # Standalone FastAPI server + lightweight HTML web UI
├── src/ldwle/                 # Modular Python package (config, dataset, losses, model, metrics, engine, viz, api)
├── tests/test_ldwle.py        # Automated pytest suite
└── docs/                      # Reference paper, Stage-II schedule, PPTX, PDF, instructions
```

---

## 1. Installation

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

*(For NVIDIA CUDA GPUs, install the matching CUDA PyTorch wheel from https://pytorch.org/get-started/locally/ before installing the remaining packages.)*

---

## 2. Dataset Setup (Kaggle, Google Colab, and Local)

This framework uses the **ExDark** dataset (12 classes: `Bicycle, Boat, Bottle, Bus, Car, Cat, Chair, Cup, Dog, Motorbike, People, Table`) and BBGT `.txt` bounding-box annotations. Datasets are **never** downloaded automatically from unverified sources.

### Option A: Kaggle Notebook
1. Upload `ldwlef.ipynb` to Kaggle and attach both the ExDark image dataset and ExDark annotation dataset via **+ Add Input**.
2. Leave `IMAGE_ROOT = None` and `ANNOTATION_ROOT = None` in Section 2 for auto-discovery under `/kaggle/input`, or set them explicitly (e.g., `Path("/kaggle/input/<owner>/ex-dark/ExDark")`).
3. Enable GPU (`Tesla T4` or `P100`) in Notebook Settings for training.

### Option B: Google Colab
1. Mount Google Drive (`from google.colab import drive; drive.mount('/content/drive')`) or extract ExDark under `/content/exdark_data`.
2. Open `ldwlef.ipynb`, set `IMAGE_ROOT` and `ANNOTATION_ROOT` if auto-discovery does not detect them, and switch Runtime to **GPU**.

### Option C: Local Windows / Linux
Place your extracted folders anywhere, e.g.:
- Images: `exdark_data/ExDark/{Bicycle,...,Table}/...`
- Annotations: `exdark_data/ExDark_Anno/{Bicycle,...,Table}/*.txt`

Then either pass `--image-root` and `--annotation-root` on the CLI, edit `config.yaml`, or set environment variables:
```bash
# Linux/macOS:
export LDWLE_IMAGE_ROOT=/path/to/ExDark
export LDWLE_ANNOTATION_ROOT=/path/to/ExDark_Anno

# PowerShell (Windows):
$env:LDWLE_IMAGE_ROOT="C:\path\to\ExDark"
$env:LDWLE_ANNOTATION_ROOT="C:\path\to\ExDark_Anno"
```

---

## 3. Training, Resuming, and Evaluation Commands

### Fresh Training (Baseline Experiment A: 320px, lr=1e-4, batch=4, 10 epochs)
```bash
python train.py --mode train_fresh --experiment-name baseline_exp_a
```

### Resume Interrupted Training
```bash
python train.py --mode resume --experiment-name baseline_exp_a
```

### Evaluate Best Validation Checkpoint on Test Split (with Raw vs. Enhanced Comparison)
```bash
python evaluate.py --checkpoint outputs/experiments/baseline_exp_a/checkpoints/ldwle_best.pth --compare-raw
```

### Run Controlled Experiments (A, B, C, D)
```bash
python run_experiments.py
# Or skip 480px on CPU:
python run_experiments.py --skip-480-on-cpu
```

### Inference & Visual Comparison Grids
```bash
python infer.py --checkpoint outputs/experiments/baseline_exp_a/checkpoints/ldwle_best.pth --confidence 0.35
# Or on specific custom images:
python infer.py --checkpoint outputs/experiments/baseline_exp_a/checkpoints/ldwle_best.pth --image path/to/dark_img.jpg
```

---

## 4. FastAPI Server & Web Interface

Start the web UI and REST API pointing to your trained checkpoint:
```bash
python app.py --checkpoint outputs/experiments/baseline_exp_a/checkpoints/ldwle_best.pth --port 8000
```
Open `http://127.0.0.1:8000` in your browser to upload a low-light image and inspect:
1. Original low-light image
2. Zero-DCE-enhanced image
3. Predicted bounding boxes, classes, and confidence scores

API Endpoints:
- `GET /` — Interactive HTML Web UI
- `GET /health` — Model/checkpoint status, device, image size, classes
- `POST /enhance` — Returns JPEG enhanced image (`?full_res=true|false`)
- `POST /detect?confidence=0.35` — Returns JSON bounding boxes mapped to original dimensions
- `POST /analyze?confidence=0.35` — Returns JSON detections + base64 images for Original, Enhanced, and Detected views

---

## 5. Automated Testing

```bash
pytest -v tests/test_ldwle.py
```

---

## 6. Measured Verification Results & Controlled Experiment Status

### Dataset Audit (Real ExDark, Verified Local Scan)
- **Images indexed:** `7,363` | **Annotation files found:** `7,363`
- **Valid image-annotation pairs:** `7,362` (`1` empty-box annotation skipped, `0` corrupt images, `0` unmatched annotations)
- **Valid bounding boxes:** `23,710` across all `12` ExDark foreground classes (`1..12`, `0 = background`)
- **Stratified Split Manifest (`outputs/split_manifest.json`):** `train = 5,154` | `val = 1,104` | `test = 1,104`

### Controlled Experiments & CPU Smoke Benchmark Table
Local verification ran on **CPU** (`Intel HD Graphics 520` host, no NVIDIA CUDA GPU; measured training speed `~3.44 s/batch` at `320x320`, `~73.8 min` per full `1,288`-batch epoch). Therefore, a 2-epoch partial-batch CPU smoke run (`70` train batches total) was executed and evaluated across the **entire 1,104-image test split**, while full 10–20 epoch GPU sweeps (Experiments A–D) are configured in `config.yaml` and `run_experiments.py` and ready to run on Kaggle/Colab GPU.

| Run / Experiment | Config | Status | Epochs / Batches Run | Test mAP@[0.5:0.95] | Test mAP@0.50 | P / R / F1 (@0.35, IoU 0.5) | Notes |
|---|---|---|---|---|---|---|---|
| `cpu_smoke_baseline` (LDWLE Enhanced) | `320px`, `lr=1e-4`, `bs=4` | **Completed (CPU smoke)** | 2 epochs (`50 + 20` train batches; 1,104 test imgs) | `0.0044` | `0.0113` | `0.000 / 0.000 / 0.000` | Verified fresh train + resume + TorchMetrics mAP + checkpoints |
| `cpu_smoke_baseline` (Enhancer Bypassed) | Same weights, raw input | **Completed (CPU smoke)** | Evaluated on 1,104 test imgs | `0.0045` | `0.0117` | `0.000 / 0.000 / 0.000` | Only 70 train steps; `ZeroDCE` luma `0.143 -> 0.138` |
| **Experiment A (Baseline)** | `320px`, `lr=1e-4`, `bs=4`, `10 epochs` | **Pending GPU** | Ready in `config.yaml` | — | — | — | Run `python run_experiments.py --experiments exp_a_baseline` on CUDA |
| **Experiment B (Lower LR)** | `320px`, `lr=5e-5`, `bs=4`, `10 epochs` | **Pending GPU** | Ready in `config.yaml` | — | — | — | Run `python run_experiments.py --experiments exp_b_lr_5e5` on CUDA |
| **Experiment C (20 Epochs + ES)** | `320px`, `lr=1e-4`, `bs=4`, `20 epochs`, `patience=5` | **Pending GPU** | Ready in `config.yaml` | — | — | — | Run `python run_experiments.py --experiments exp_c_20epochs_es` on CUDA |
| **Experiment D (480px Resolution)** | `480px`, `lr=1e-4`, `bs=2`, `10 epochs` | **Pending GPU** | Architecture/480px forward+backward verified | — | — | — | Run `python run_experiments.py --experiments exp_d_size_480` on CUDA |

---

## 7. Key Fixes Applied Over Previous Project Version
1. **Fixed Off-by-One Class Label Mapping:** Corrected `CLASS_TO_ID` from `0..11` back to `1..12` (with `0 = __background__`) so `Bicycle` is no longer swallowed by background and all 12 ExDark classes train/evaluate consistently.
2. **Portable Dataset & Relative-Path Split Manifest:** Added safe Kaggle/Colab/Local auto-discovery, `__MACOSX` and `._*` AppleDouble filtering, BBGT coordinate clipping, and stratified relative-path `split_manifest.json`.
3. **True Multi-Resolution SSDLite Support:** Updated `detector.transform` (`min_size`, `max_size`, `fixed_size`) and device-safe anchor generation so `480x480` experiments run natively at `480x480`.
4. **Scientific Training & Checkpointing:** Added explicit `train_fresh` / `resume` / `evaluate` modes, CUDA AMP `GradScaler`, finite loss/gradient guards, separate logging of detection + 4 enhancement sub-losses, LR scheduling, early stopping, and validation-mAP best checkpoint selection.
5. **Standard COCO & Per-Class Metrics:** Integrated `torchmetrics.detection.MeanAveragePrecision` (capping top-100 detections per COCO `maxDets=100` to avoid spurious warnings), per-class AP and P/R/F1, fallback VOC-style AP@0.50, and raw-vs-enhanced test evaluation.
