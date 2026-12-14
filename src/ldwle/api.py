"""FastAPI inference server and lightweight interactive web UI for LDWLE."""

from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, Response
from PIL import Image, UnidentifiedImageError
import torch
from torchvision.transforms import functional as TF

from .dataset import EXDARK_CLASSES, ID_TO_CLASS
from .engine import load_model_from_checkpoint
from .model import LDWLE
from .visualization import render_detections_pil

_HTML_UI = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>LDWLE — Low-Light Object Detection Demo</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --ok: #22c55e;
      --warn: #f59e0b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.5;
    }
    .container { max-width: 1200px; margin: 0 auto; padding: 24px; }
    header {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 12px; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 24px;
    }
    h1 { margin: 0; font-size: 1.5rem; }
    .subtitle { color: var(--muted); font-size: 0.9rem; margin-top: 4px; }
    .badge {
      padding: 6px 12px; border-radius: 999px; font-size: 0.85rem; font-weight: 600;
      background: var(--card); border: 1px solid var(--border);
    }
    .badge.ok { border-color: var(--ok); color: var(--ok); }
    .badge.warn { border-color: var(--warn); color: var(--warn); }
    .panel {
      background: var(--card); border: 1px solid var(--border); border-radius: 12px;
      padding: 20px; margin-bottom: 24px;
    }
    .controls { display: flex; flex-wrap: wrap; gap: 16px; align-items: center; }
    input[type="file"] { color: var(--text); }
    button {
      background: var(--accent); color: #082f49; border: none; border-radius: 8px;
      padding: 10px 20px; font-weight: 700; cursor: pointer; font-size: 0.95rem;
    }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; }
    .img-card {
      background: #0b1220; border: 1px solid var(--border); border-radius: 10px; padding: 12px;
    }
    .img-card h3 { margin: 0 0 8px 0; font-size: 0.95rem; color: var(--accent); }
    .img-card img { width: 100%; height: auto; border-radius: 6px; display: block; }
    table { width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 0.9rem; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); }
    .error { color: #f87171; margin-top: 10px; font-weight: 600; }
    .stats { display: flex; flex-wrap: wrap; gap: 18px; color: var(--muted); font-size: 0.9rem; margin-top: 10px; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>LDWLE — Self-Supervised Low-Light Object Detection</h1>
        <div class="subtitle">Pipeline: ExDark Input &rarr; Zero-DCE-Inspired Enhancement &rarr; MobileNetV3-Large SSDLite320</div>
      </div>
      <div id="statusBadge" class="badge">Checking model status...</div>
    </header>

    <div class="panel">
      <div class="controls">
        <input id="fileInput" type="file" accept="image/*" />
        <label>
          Confidence: <strong id="confVal">0.35</strong>
          <input id="confSlider" type="range" min="0.05" max="0.90" step="0.05" value="0.35" />
        </label>
        <button id="runBtn">Enhance &amp; Detect</button>
      </div>
      <div id="errorMsg" class="error"></div>
      <div id="statsBar" class="stats"></div>
    </div>

    <div id="resultsArea" style="display:none;">
      <div class="grid">
        <div class="img-card">
          <h3>1. Original Low-Light Image</h3>
          <img id="origImg" alt="Original image" />
        </div>
        <div class="img-card">
          <h3>2. Zero-DCE Enhanced Image</h3>
          <img id="enhImg" alt="Enhanced image" />
        </div>
        <div class="img-card">
          <h3>3. Detected Objects (LDWLE)</h3>
          <img id="detImg" alt="Detected objects" />
        </div>
      </div>

      <div class="panel" style="margin-top:20px;">
        <h3 style="margin-top:0;">Detected Objects</h3>
        <table>
          <thead>
            <tr><th>#</th><th>Class</th><th>Confidence</th><th>Bounding Box [x1, y1, x2, y2]</th></tr>
          </thead>
          <tbody id="detTable"></tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    const badge = document.getElementById("statusBadge");
    const slider = document.getElementById("confSlider");
    const confVal = document.getElementById("confVal");
    const runBtn = document.getElementById("runBtn");
    const fileInput = document.getElementById("fileInput");
    const errEl = document.getElementById("errorMsg");

    slider.addEventListener("input", () => { confVal.textContent = Number(slider.value).toFixed(2); });

    async function checkHealth() {
      try {
        const res = await fetch("/health");
        const data = await res.json();
        if (data.model_loaded) {
          badge.textContent = `Ready (${data.device}, ${data.image_size}px)`;
          badge.className = "badge ok";
        } else {
          badge.textContent = "No checkpoint loaded";
          badge.className = "badge warn";
        }
      } catch {
        badge.textContent = "API unreachable";
        badge.className = "badge warn";
      }
    }
    checkHealth();

    runBtn.addEventListener("click", async () => {
      errEl.textContent = "";
      const file = fileInput.files[0];
      if (!file) { errEl.textContent = "Please select an image first."; return; }
      runBtn.disabled = true;
      runBtn.textContent = "Running...";
      try {
        const form = new FormData();
        form.append("file", file);
        const res = await fetch(`/analyze?confidence=${slider.value}`, { method: "POST", body: form });
        const data = await res.json();
        if (!res.ok) { throw new Error(data.detail || "Inference failed"); }

        document.getElementById("origImg").src = data.original_image_data_uri;
        document.getElementById("enhImg").src = data.enhanced_image_data_uri;
        document.getElementById("detImg").src = data.detected_image_data_uri;
        document.getElementById("statsBar").textContent =
          `Size: ${data.image_width}x${data.image_height} | ` +
          `Mean Luma: ${data.mean_input_luma.toFixed(3)} -> ${data.mean_enhanced_luma.toFixed(3)} | ` +
          `Detections: ${data.detections_count} | Latency: ${data.latency_ms.toFixed(1)} ms`;

        const tbody = document.getElementById("detTable");
        tbody.innerHTML = "";
        if (data.detections.length === 0) {
          tbody.innerHTML = "<tr><td colspan='4'>No objects detected above confidence threshold.</td></tr>";
        } else {
          data.detections.forEach((d, idx) => {
            const tr = document.createElement("tr");
            tr.innerHTML = `<td>${idx + 1}</td><td><strong>${d.class_name}</strong></td>` +
              `<td>${(d.confidence * 100).toFixed(1)}%</td><td>[${d.box.join(", ")}]</td>`;
            tbody.appendChild(tr);
          });
        }
        document.getElementById("resultsArea").style.display = "block";
      } catch (e) {
        errEl.textContent = e.message;
      } finally {
        runBtn.disabled = false;
        runBtn.textContent = "Enhance & Detect";
      }
    });
  </script>
</body>
</html>
"""


def _discover_best_checkpoint(explicit_path: Optional[Path] = None) -> Optional[Path]:
    if explicit_path is not None:
        return Path(explicit_path)
    env_ckpt = os.environ.get("LDWLE_CHECKPOINT")
    if env_ckpt:
        return Path(env_ckpt)
    candidates = [
        Path("./outputs/experiments/baseline_exp_a/checkpoints/ldwle_best.pth"),
        Path("./outputs/checkpoints/ldwle_best.pth"),
        Path("./checkpoints/ldwle_best.pth"),
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    found = sorted(Path("./outputs").rglob("ldwle_best.pth")) if Path("./outputs").exists() else []
    return found[0] if found else None


def _pil_to_jpeg_data_uri(im: Image.Image, quality: int = 92) -> str:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _read_uploaded_image(file: UploadFile) -> Image.Image:
    allowed_types = {"image/jpeg", "image/jpg", "image/png", "image/bmp", "image/webp"}
    if file.content_type and not file.content_type.lower().startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported content type '{file.content_type}'. Upload an image file (JPEG, PNG, BMP, WEBP).",
        )
    raw = file.file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        with Image.open(io.BytesIO(raw)) as src:
            pil = src.convert("RGB")
        return pil
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid or corrupted image file: {exc}") from exc


def create_app(
    *,
    model: Optional[LDWLE] = None,
    checkpoint_path: Optional[Path] = None,
    default_confidence: float = 0.35,
    device: Optional[torch.device] = None,
) -> FastAPI:
    """Create the LDWLE FastAPI application with health, enhance, detect, analyze, and UI."""
    resolved_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state: Dict[str, Any] = {
        "model": model,
        "checkpoint_path": str(checkpoint_path) if checkpoint_path else None,
        "checkpoint_epoch": None,
        "load_error": None,
        "device": resolved_device,
        "image_size": model.image_size if model is not None else 320,
    }

    if state["model"] is None:
        ckpt_file = _discover_best_checkpoint(checkpoint_path)
        if ckpt_file is not None and ckpt_file.exists():
            try:
                loaded_model, ckpt_meta = load_model_from_checkpoint(ckpt_file, resolved_device)
                state["model"] = loaded_model
                state["checkpoint_path"] = str(ckpt_file)
                state["checkpoint_epoch"] = ckpt_meta.get("epoch")
                state["image_size"] = loaded_model.image_size
            except Exception as exc:
                state["load_error"] = f"{type(exc).__name__}: {exc}"
        else:
            state["load_error"] = (
                f"No trained checkpoint found (checked {ckpt_file or 'outputs/**/ldwle_best.pth'}). "
                "Train a model first or set LDWLE_CHECKPOINT."
            )
    else:
        state["model"].eval()

    app = FastAPI(
        title="LDWLE Low-Light Object Detection API",
        description="Zero-DCE-inspired enhancement + MobileNetV3-Large SSDLite320 on ExDark.",
        version="2.0.0",
    )
    app.state.ldwle = state

    def _require_model() -> LDWLE:
        m = state["model"]
        if m is None:
            raise HTTPException(status_code=503, detail=state["load_error"] or "Model checkpoint is not loaded.")
        m.eval()
        return m

    @app.get("/", response_class=HTMLResponse)
    def home() -> HTMLResponse:
        return HTMLResponse(content=_HTML_UI)

    @app.get("/health")
    def health() -> Dict[str, Any]:
        loaded = state["model"] is not None
        return {
            "project": "LDWLE",
            "status": "healthy" if loaded else "degraded",
            "model_loaded": loaded,
            "checkpoint_path": state["checkpoint_path"],
            "checkpoint_epoch": state["checkpoint_epoch"],
            "device": str(state["device"]),
            "image_size": state["image_size"],
            "classes": EXDARK_CLASSES,
            "error": state["load_error"],
        }

    @app.post("/enhance")
    @torch.inference_mode()
    def enhance_endpoint(
        file: UploadFile = File(...),
        full_res: bool = Query(default=True, description="Upsample learned curves to preserve original resolution"),
    ) -> Response:
        active_model = _require_model()
        pil = _read_uploaded_image(file)
        dev = state["device"]
        img_size = int(active_model.image_size)

        try:
            if full_res:
                full_tensor = TF.to_tensor(pil).to(dev)
                enhanced, _ = active_model.enhancer.enhance_preserving_resolution(full_tensor, work_size=img_size)
            else:
                resized = pil.resize((img_size, img_size), Image.Resampling.BILINEAR)
                x = TF.to_tensor(resized).to(dev)
                enhanced, _ = active_model.enhancer(x.unsqueeze(0))
                enhanced = enhanced.squeeze(0)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Enhancement inference failed: {exc}") from exc

        out_pil = TF.to_pil_image(enhanced.detach().cpu().clamp(0.0, 1.0))
        buf = io.BytesIO()
        out_pil.save(buf, format="JPEG", quality=95)
        return Response(content=buf.getvalue(), media_type="image/jpeg")

    def _run_detection(pil: Image.Image, confidence: float) -> Dict[str, Any]:
        active_model = _require_model()
        dev = state["device"]
        img_size = int(active_model.image_size)
        orig_w, orig_h = pil.size

        t0 = time.perf_counter()
        resized = pil.resize((img_size, img_size), Image.Resampling.BILINEAR)
        x = TF.to_tensor(resized).to(dev)

        detections_list, enhanced_list, _ = active_model([x], targets=None, bypass_enhancer=False)
        pred = detections_list[0]
        enh_320 = enhanced_list[0]

        scores = pred["scores"].detach().cpu()
        boxes = pred["boxes"].detach().cpu()
        labels = pred["labels"].detach().cpu()
        keep = scores >= float(confidence)

        scale_x = float(orig_w) / float(img_size)
        scale_y = float(orig_h) / float(img_size)

        detections: List[Dict[str, Any]] = []
        boxes_orig: List[List[float]] = []
        labels_orig: List[int] = []
        scores_orig: List[float] = []

        for box, lab, sc in zip(boxes[keep], labels[keep], scores[keep]):
            x1, y1, x2, y2 = box.tolist()
            ox1 = max(0.0, min(x1 * scale_x, float(orig_w)))
            oy1 = max(0.0, min(y1 * scale_y, float(orig_h)))
            ox2 = max(0.0, min(x2 * scale_x, float(orig_w)))
            oy2 = max(0.0, min(y2 * scale_y, float(orig_h)))
            cid = int(lab)
            conf_f = float(sc)
            boxes_orig.append([ox1, oy1, ox2, oy2])
            labels_orig.append(cid)
            scores_orig.append(conf_f)
            detections.append(
                {
                    "class_id": cid,
                    "class_name": ID_TO_CLASS.get(cid, f"Unknown({cid})"),
                    "confidence": round(conf_f, 4),
                    "box": [round(ox1, 2), round(oy1, 2), round(ox2, 2), round(oy2, 2)],
                }
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "image_width": orig_w,
            "image_height": orig_h,
            "confidence_threshold": float(confidence),
            "detections_count": len(detections),
            "detections": detections,
            "mean_input_luma": float(x.detach().float().mean().cpu()),
            "mean_enhanced_luma": float(enh_320.detach().float().mean().cpu()),
            "latency_ms": round(latency_ms, 2),
            "_boxes_orig": boxes_orig,
            "_labels_orig": labels_orig,
            "_scores_orig": scores_orig,
        }

    @app.post("/detect")
    @torch.inference_mode()
    def detect_endpoint(
        file: UploadFile = File(...),
        confidence: float = Query(default=default_confidence, ge=0.0, le=1.0),
    ) -> Dict[str, Any]:
        pil = _read_uploaded_image(file)
        try:
            res = _run_detection(pil, confidence=confidence)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Detection inference failed: {exc}") from exc
        res.pop("_boxes_orig", None)
        res.pop("_labels_orig", None)
        res.pop("_scores_orig", None)
        return res

    @app.post("/analyze")
    @torch.inference_mode()
    def analyze_endpoint(
        file: UploadFile = File(...),
        confidence: float = Query(default=default_confidence, ge=0.0, le=1.0),
    ) -> Dict[str, Any]:
        active_model = _require_model()
        pil = _read_uploaded_image(file)
        dev = state["device"]
        img_size = int(active_model.image_size)
        try:
            res = _run_detection(pil, confidence=confidence)
            full_tensor = TF.to_tensor(pil).to(dev)
            enh_full, _ = active_model.enhancer.enhance_preserving_resolution(full_tensor, work_size=img_size)
            enh_pil = TF.to_pil_image(enh_full.detach().cpu().clamp(0.0, 1.0))
            det_pil = render_detections_pil(
                enh_pil,
                res.pop("_boxes_orig"),
                res.pop("_labels_orig"),
                res.pop("_scores_orig"),
            )
            res["original_image_data_uri"] = _pil_to_jpeg_data_uri(pil)
            res["enhanced_image_data_uri"] = _pil_to_jpeg_data_uri(enh_pil)
            res["detected_image_data_uri"] = _pil_to_jpeg_data_uri(det_pil)
            return res
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}") from exc

    return app
