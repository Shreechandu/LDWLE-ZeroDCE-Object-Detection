"""CLI entrypoint for training, resuming, or evaluating LDWLE on ExDark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ldwle.config import LDWLEConfig, get_environment_info, set_seed
from ldwle.dataset import build_dataloaders, create_or_load_split_manifest, load_exdark_records
from ldwle.engine import run_training_pipeline
from ldwle.visualization import plot_class_distribution, plot_ground_truth_samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Train, resume, or evaluate LDWLE on ExDark.")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--mode", choices=["train_fresh", "resume", "evaluate"], default=None)
    parser.add_argument("--experiment-name", type=str, default=None)
    parser.add_argument("--image-root", type=Path, default=None)
    parser.add_argument("--annotation-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--enhancement-mode", choices=["joint", "detector_only"], default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--max-train-batches", type=int, default=None, help="Optional cap for smoke tests")
    parser.add_argument("--max-val-batches", type=int, default=None, help="Optional cap for smoke tests")
    args = parser.parse_args()

    cfg = LDWLEConfig.from_yaml(args.config) if args.config.exists() else LDWLEConfig()
    if args.mode:
        cfg.run_mode = args.mode
    if args.experiment_name:
        cfg.experiment_name = args.experiment_name
    if args.image_root:
        cfg.image_root = str(args.image_root)
    if args.annotation_root:
        cfg.annotation_root = str(args.annotation_root)
    if args.output_dir:
        cfg.output_dir = str(args.output_dir)
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.lr is not None:
        cfg.lr = args.lr
    if args.image_size is not None:
        cfg.image_size = args.image_size
    if args.enhancement_mode is not None:
        cfg.enhancement_mode = args.enhancement_mode
    if args.patience is not None:
        cfg.early_stopping_patience = args.patience
    if args.num_workers is not None:
        cfg.num_workers = args.num_workers

    set_seed(cfg.seed)
    device, amp_enabled = cfg.resolve_device()
    print("Environment info:", json.dumps(get_environment_info(), indent=2))
    print(f"Selected device: {device} | AMP active: {amp_enabled} | Run mode: {cfg.run_mode}")

    img_root, ann_root = cfg.resolve_dataset_paths()
    records, report = load_exdark_records(img_root, ann_root)
    print(report.format_summary())

    cfg.ensure_dirs()
    (Path(cfg.output_dir) / "dataset_report.json").write_text(
        json.dumps(report.to_dict(), indent=2),
        encoding="utf-8",
    )
    plot_class_distribution(
        report.class_box_counts,
        report.class_image_counts,
        Path(cfg.output_dir) / "dataset_class_distribution.png",
    )
    plot_ground_truth_samples(records, Path(cfg.output_dir) / "dataset_gt_samples.png", max_samples=6)

    train_recs, val_recs, test_recs, split_status = create_or_load_split_manifest(
        records,
        cfg.manifest_path,
        val_fraction=cfg.val_fraction,
        test_fraction=cfg.test_fraction,
        seed=cfg.seed,
        stratify=cfg.stratified_split,
    )
    print(f"Split manifest ({split_status}): train={len(train_recs)}, val={len(val_recs)}, test={len(test_recs)}")

    train_loader, val_loader, test_loader = build_dataloaders(
        train_recs,
        val_recs,
        test_recs,
        image_size=cfg.image_size,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=amp_enabled,
    )

    results = run_training_pipeline(
        cfg,
        train_loader,
        val_loader,
        test_loader,
        max_train_batches=args.max_train_batches,
        max_val_batches=args.max_val_batches,
    )
    print("\n=== Final Test Metrics ===")
    summary_print = {k: v for k, v in results["test_metrics"].items() if k != "per_class"}
    print(json.dumps(summary_print, indent=2))


if __name__ == "__main__":
    main()
