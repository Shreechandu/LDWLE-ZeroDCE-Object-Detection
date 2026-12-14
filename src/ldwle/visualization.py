"""Visualization utilities for dataset inspection, training curves, and detection comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from .dataset import EXDARK_CLASSES, ID_TO_CLASS

# Distinct readable palette for the 12 ExDark classes
PALETTE: List[Tuple[int, int, int]] = [
    (255, 89, 94),
    (255, 146, 76),
    (255, 202, 58),
    (138, 201, 38),
    (25, 130, 196),
    (106, 76, 147),
    (0, 187, 249),
    (0, 245, 212),
    (241, 91, 181),
    (254, 228, 64),
    (58, 134, 255),
    (251, 86, 7),
]


def _color_for_label(label_id: int) -> Tuple[int, int, int]:
    return PALETTE[(int(label_id) - 1) % len(PALETTE)]


def render_detections_pil(
    image: Image.Image,
    boxes: Sequence[Sequence[float]],
    labels: Sequence[int],
    scores: Optional[Sequence[float]] = None,
    id_to_class: Dict[int, str] = ID_TO_CLASS,
    line_width: int = 3,
) -> Image.Image:
    """Draw bounding boxes, class names, and optional confidence scores onto a PIL image."""
    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()

    for idx, (box, lab) in enumerate(zip(boxes, labels)):
        x1, y1, x2, y2 = [float(v) for v in box]
        cid = int(lab)
        color = _color_for_label(cid)
        cname = id_to_class.get(cid, f"cls_{cid}")
        text = f"{cname} {float(scores[idx]):.2f}" if scores is not None else cname

        for offset in range(max(1, line_width)):
            draw.rectangle([x1 - offset, y1 - offset, x2 + offset, y2 + offset], outline=color)

        bbox = draw.textbbox((x1, max(0.0, y1 - 14)), text, font=font)
        pad = 2
        draw.rectangle([bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad], fill=(15, 15, 20))
        draw.text((bbox[0], bbox[1]), text, fill=(255, 235, 59), font=font)

    return annotated


def plot_class_distribution(
    class_box_counts: Dict[str, int],
    class_image_counts: Dict[str, int],
    save_path: Path,
) -> Path:
    """Save bar charts of ExDark box and primary-folder image counts per class."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    classes = list(EXDARK_CLASSES)
    boxes = [class_box_counts.get(c, 0) for c in classes]
    imgs = [class_image_counts.get(c, 0) for c in classes]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].barh(classes, boxes, color="#2b6cb0")
    axes[0].set_title("ExDark Bounding Boxes per Class")
    axes[0].set_xlabel("Box Count")
    axes[0].invert_yaxis()
    axes[0].grid(axis="x", alpha=0.3)

    axes[1].barh(classes, imgs, color="#2f855a")
    axes[1].set_title("ExDark Images per Category Folder")
    axes[1].set_xlabel("Image Count")
    axes[1].invert_yaxis()
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout(pad=1.5, h_pad=2.2)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_ground_truth_samples(
    records: Sequence[Dict[str, Any]],
    save_path: Path,
    max_samples: int = 6,
) -> Path:
    """Save a grid of sample ExDark images with validated ground-truth bounding boxes."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # Pick diverse categories when possible
    selected: List[Dict[str, Any]] = []
    seen_cats = set()
    for r in records:
        if r["category"] not in seen_cats:
            selected.append(r)
            seen_cats.add(r["category"])
            if len(selected) >= max_samples:
                break
    for r in records:
        if len(selected) >= max_samples:
            break
        if r not in selected:
            selected.append(r)

    cols = min(3, max(1, len(selected)))
    rows = int(np.ceil(len(selected) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    axes_flat = np.array(axes).reshape(-1) if isinstance(axes, np.ndarray) or len(selected) > 1 else [axes]

    for ax, rec in zip(axes_flat, selected):
        with Image.open(rec["image_path"]) as im:
            rgb = im.convert("RGB")
        mean_luma = float(np.asarray(rgb, dtype=np.float32).mean() / 255.0)
        ax.imshow(rgb)
        for box, lab in zip(rec["boxes"], rec["labels"]):
            x1, y1, x2, y2 = box
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="#ff4d4f", linewidth=2))
            cname = ID_TO_CLASS.get(int(lab), f"id={lab}")
            ax.text(
                x1,
                max(0.0, y1 - 4),
                cname,
                color="yellow",
                fontsize=8,
                bbox=dict(facecolor="black", alpha=0.7, pad=1.5),
            )
        ax.set_title(f"{rec['category']} | {Path(rec['image_path']).name}\nluma={mean_luma:.3f}", fontsize=9)
        ax.axis("off")

    for ax in axes_flat[len(selected) :]:
        ax.axis("off")

    plt.tight_layout(pad=1.5, h_pad=2.2)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_training_curves(history_csv: Path, save_path: Path) -> Optional[Path]:
    """Plot training loss breakdown and validation detection metrics from history CSV."""
    history_csv = Path(history_csv)
    if not history_csv.exists():
        return None
    df = pd.read_csv(history_csv)
    if df.empty:
        return None

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(df["epoch"], df["train_loss"], marker="o", label="Total loss")
    if "detection_loss" in df.columns:
        axes[0].plot(df["epoch"], df["detection_loss"], marker="s", linestyle="--", label="Detection loss")
    if "enhancement_loss" in df.columns:
        axes[0].plot(df["epoch"], df["enhancement_loss"], marker="^", linestyle=":", label="Enhancement loss (raw)")
    axes[0].set_title("Training Loss Components")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    if "val_map_50" in df.columns and df["val_map_50"].notna().any():
        axes[1].plot(df["epoch"], df["val_map_50"], marker="o", label="Val mAP@0.50")
    if "val_map" in df.columns and df["val_map"].notna().any():
        axes[1].plot(df["epoch"], df["val_map"], marker="s", label="Val mAP@[0.5:0.95]")
    if "val_f1@score_iou50" in df.columns:
        axes[1].plot(df["epoch"], df["val_f1@score_iou50"], marker="^", linestyle="--", label="Val F1@0.50")
    axes[1].set_title("Validation Detection Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout(pad=1.5, h_pad=2.2)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def save_detection_comparison_panel(
    items: Sequence[Dict[str, Any]],
    save_path: Path,
) -> Path:
    """Render a multi-row 4-column visual comparison:

    Col 1: Original low-light image (+ Ground Truth if provided)
    Col 2: Zero-DCE enhanced image
    Col 3: Detector predictions on Original (enhancer bypassed)
    Col 4: Detector predictions on Zero-DCE Enhanced (LDWLE)
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    n_rows = len(items)
    fig, axes = plt.subplots(n_rows, 4, figsize=(20, 4.8 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, item in enumerate(items):
        orig_pil: Image.Image = item["orig_pil"]
        enh_pil: Image.Image = item["enh_pil"]
        raw_pred = item.get("raw_pred")
        enh_pred = item["enh_pred"]
        gt_boxes = item.get("gt_boxes")
        gt_labels = item.get("gt_labels")
        title_prefix = item.get("label", f"Sample {row_idx + 1}")

        orig_luma = float(np.asarray(orig_pil, dtype=np.float32).mean() / 255.0)
        enh_luma = float(np.asarray(enh_pil, dtype=np.float32).mean() / 255.0)

        gt_vis = (
            render_detections_pil(orig_pil, gt_boxes, gt_labels)
            if gt_boxes is not None and gt_labels is not None
            else orig_pil
        )
        enh_det_vis = render_detections_pil(
            enh_pil,
            enh_pred["boxes"],
            enh_pred["labels"],
            enh_pred["scores"],
        )

        axes[row_idx, 0].imshow(gt_vis)
        axes[row_idx, 0].set_title(f"{title_prefix}\nOriginal + GT (luma={orig_luma:.3f})", fontsize=10)

        axes[row_idx, 1].imshow(enh_pil)
        axes[row_idx, 1].set_title(f"Zero-DCE Enhanced\n(luma={enh_luma:.3f})", fontsize=10)

        if raw_pred is not None:
            raw_det_vis = render_detections_pil(
                orig_pil,
                raw_pred["boxes"],
                raw_pred["labels"],
                raw_pred["scores"],
            )
            axes[row_idx, 2].imshow(raw_det_vis)
            axes[row_idx, 2].set_title(f"Detector on Original\n({len(raw_pred['boxes'])} detections)", fontsize=10)
        else:
            axes[row_idx, 2].imshow(orig_pil)
            axes[row_idx, 2].set_title("Original Image", fontsize=10)

        axes[row_idx, 3].imshow(enh_det_vis)
        axes[row_idx, 3].set_title(f"LDWLE (Enhanced + Det)\n({len(enh_pred['boxes'])} detections)", fontsize=10)

        for c in range(4):
            axes[row_idx, c].axis("off")

    plt.tight_layout(pad=1.5, h_pad=2.2)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path
