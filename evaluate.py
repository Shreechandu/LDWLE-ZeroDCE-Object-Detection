"""CLI entrypoint for standalone evaluation (enhanced vs raw) on the fixed test split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from torch.utils.data import DataLoader

from ldwle.config import LDWLEConfig, set_seed
from ldwle.dataset import ExDarkDataset, collate_fn, create_or_load_split_manifest, load_exdark_records
from ldwle.engine import load_model_from_checkpoint
from ldwle.metrics import evaluate_detector, per_class_dataframe


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an LDWLE checkpoint on the ExDark test split.")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, default=None)
    parser.add_argument("--annotation-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--score-threshold", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--compare-raw", action="store_true", help="Also evaluate with enhancer bypassed")
    args = parser.parse_args()

    cfg = LDWLEConfig.from_yaml(args.config) if args.config.exists() else LDWLEConfig()
    if args.image_root:
        cfg.image_root = str(args.image_root)
    if args.annotation_root:
        cfg.annotation_root = str(args.annotation_root)
    if args.output_dir:
        cfg.output_dir = str(args.output_dir)
    if args.score_threshold is not None:
        cfg.score_threshold = args.score_threshold

    set_seed(cfg.seed)
    device, _ = cfg.resolve_device()
    model, ckpt = load_model_from_checkpoint(args.checkpoint, device)
    img_size = model.image_size

    img_root, ann_root = cfg.resolve_dataset_paths()
    records, _ = load_exdark_records(img_root, ann_root)
    _, _, test_recs, split_status = create_or_load_split_manifest(
        records,
        cfg.manifest_path,
        val_fraction=cfg.val_fraction,
        test_fraction=cfg.test_fraction,
        seed=cfg.seed,
        stratify=cfg.stratified_split,
    )
    print(f"Using test split ({split_status}): {len(test_recs)} images at {img_size}x{img_size}")

    test_ds = ExDarkDataset(test_recs, image_size=img_size)
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size or cfg.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )
    if args.max_batches is not None:
        from itertools import islice
        eval_iterable = list(islice(test_loader, args.max_batches))
    else:
        eval_iterable = test_loader

    metrics = evaluate_detector(
        model,
        eval_iterable,  # type: ignore[arg-type]
        device,
        score_threshold=cfg.score_threshold,
        iou_threshold=cfg.iou_threshold,
        max_detections_per_image=cfg.max_detections_per_image,
        bypass_enhancer=False,
    )
    metrics["checkpoint"] = str(args.checkpoint)
    metrics["checkpoint_epoch"] = ckpt.get("epoch")

    out_dir = Path(cfg.output_dir) / "evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    per_class_dataframe(metrics).to_csv(out_dir / "per_class_metrics.csv", index=False)

    print("=== Evaluation Results (LDWLE Enhanced) ===")
    print(json.dumps({k: v for k, v in metrics.items() if k != "per_class"}, indent=2))

    if args.compare_raw:
        raw_metrics = evaluate_detector(
            model,
            eval_iterable,  # type: ignore[arg-type]
            device,
            score_threshold=cfg.score_threshold,
            iou_threshold=cfg.iou_threshold,
            max_detections_per_image=cfg.max_detections_per_image,
            bypass_enhancer=True,
        )
        comp = {
            "raw_low_light": {k: v for k, v in raw_metrics.items() if k != "per_class"},
            "zerodce_enhanced": {k: v for k, v in metrics.items() if k != "per_class"},
        }
        (out_dir / "raw_vs_enhanced.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")
        print("\n=== Raw vs. Zero-DCE Enhanced Comparison ===")
        print(json.dumps(comp, indent=2))


if __name__ == "__main__":
    main()
