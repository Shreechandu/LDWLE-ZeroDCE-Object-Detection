"""CLI entrypoint for single-image / test-split visual comparison inference."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from PIL import Image
import torch
from torchvision.transforms import functional as TF

from ldwle.config import LDWLEConfig
from ldwle.dataset import ID_TO_CLASS, create_or_load_split_manifest, load_exdark_records
from ldwle.engine import load_model_from_checkpoint
from ldwle.visualization import save_detection_comparison_panel


@torch.inference_mode()
def infer_single_image(
    model,
    image_path: Path,
    device: torch.device,
    score_threshold: float = 0.35,
) -> Dict[str, Any]:
    if not Path(image_path).exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")
    with Image.open(image_path) as src:
        orig_pil = src.convert("RGB")
    orig_w, orig_h = orig_pil.size
    img_size = model.image_size

    resized = orig_pil.resize((img_size, img_size), Image.Resampling.BILINEAR)
    x = TF.to_tensor(resized).to(device)

    det_enh_list, _, _ = model([x], targets=None, bypass_enhancer=False)
    det_raw_list, _, _ = model([x], targets=None, bypass_enhancer=True)

    full_tensor = TF.to_tensor(orig_pil).to(device)
    enh_full, _ = model.enhancer.enhance_preserving_resolution(full_tensor, work_size=img_size)
    enh_pil = TF.to_pil_image(enh_full.detach().cpu().clamp(0.0, 1.0))

    def _unpack(pred: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        scores = pred["scores"].detach().cpu()
        boxes = pred["boxes"].detach().cpu()
        labels = pred["labels"].detach().cpu()
        keep = scores >= score_threshold
        boxes_k = boxes[keep].clone()
        boxes_k[:, [0, 2]] *= float(orig_w) / float(img_size)
        boxes_k[:, [1, 3]] *= float(orig_h) / float(img_size)
        return {
            "boxes": boxes_k.tolist(),
            "labels": labels[keep].tolist(),
            "scores": scores[keep].tolist(),
        }

    return {
        "orig_pil": orig_pil,
        "enh_pil": enh_pil,
        "enh_pred": _unpack(det_enh_list[0]),
        "raw_pred": _unpack(det_raw_list[0]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LDWLE inference and generate side-by-side visuals.")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, nargs="*", default=None, help="Explicit image file(s)")
    parser.add_argument("--image-root", type=Path, default=None)
    parser.add_argument("--annotation-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "inference")
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--num-test-samples", type=int, default=4, help="Test images when --image is omitted")
    args = parser.parse_args()

    cfg = LDWLEConfig.from_yaml(args.config) if args.config.exists() else LDWLEConfig()
    if args.image_root:
        cfg.image_root = str(args.image_root)
    if args.annotation_root:
        cfg.annotation_root = str(args.annotation_root)

    device, _ = cfg.resolve_device()
    model, _ = load_model_from_checkpoint(args.checkpoint, device)

    panel_items: List[Dict[str, Any]] = []
    json_results: List[Dict[str, Any]] = []

    if args.image:
        for img_p in args.image:
            res = infer_single_image(model, img_p, device, score_threshold=args.confidence)
            panel_items.append({"label": img_p.name, **res})
            json_results.append(
                {
                    "image": str(img_p),
                    "detections": [
                        {"class_name": ID_TO_CLASS.get(l, "?"), "confidence": round(s, 4), "box": [round(v, 2) for v in b]}
                        for b, l, s in zip(res["enh_pred"]["boxes"], res["enh_pred"]["labels"], res["enh_pred"]["scores"])
                    ],
                }
            )
    else:
        img_root, ann_root = cfg.resolve_dataset_paths()
        records, _ = load_exdark_records(img_root, ann_root)
        _, _, test_recs, _ = create_or_load_split_manifest(
            records,
            cfg.manifest_path,
            val_fraction=cfg.val_fraction,
            test_fraction=cfg.test_fraction,
            seed=cfg.seed,
            stratify=cfg.stratified_split,
        )
        # Pick test images from diverse categories
        picked = []
        seen_cats = set()
        for r in test_recs:
            if r["category"] not in seen_cats:
                picked.append(r)
                seen_cats.add(r["category"])
                if len(picked) >= args.num_test_samples:
                    break
        for r in picked:
            res = infer_single_image(model, Path(r["image_path"]), device, score_threshold=args.confidence)
            panel_items.append(
                {
                    "label": f"{r['category']} / {Path(r['image_path']).name}",
                    "gt_boxes": r["boxes"],
                    "gt_labels": r["labels"],
                    **res,
                }
            )
            json_results.append(
                {
                    "image": r["rel_path"],
                    "category": r["category"],
                    "enh_detections": len(res["enh_pred"]["boxes"]),
                    "raw_detections": len(res["raw_pred"]["boxes"]),
                }
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    panel_path = save_detection_comparison_panel(panel_items, args.output_dir / "comparison_panel.png")
    (args.output_dir / "predictions.json").write_text(json.dumps(json_results, indent=2), encoding="utf-8")
    print(f"Saved comparison visual panel to {panel_path}")
    print(json.dumps(json_results, indent=2))


if __name__ == "__main__":
    main()
