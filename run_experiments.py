"""Controlled experiment suite runner (Experiments A, B, C, D) on fixed ExDark splits."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ldwle.config import LDWLEConfig, set_seed
from ldwle.dataset import build_dataloaders, create_or_load_split_manifest, load_exdark_records
from ldwle.engine import run_training_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled LDWLE experiments A, B, C, D.")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=["exp_a_baseline", "exp_b_lr_5e5", "exp_c_20epochs_es", "exp_d_size_480"],
    )
    parser.add_argument("--image-root", type=Path, default=None)
    parser.add_argument("--annotation-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--skip-480-on-cpu", action="store_true")
    args = parser.parse_args()

    raw_yaml = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    exp_defs = raw_yaml.get("experiments", {})
    base_cfg = LDWLEConfig.from_yaml(args.config)
    if args.image_root:
        base_cfg.image_root = str(args.image_root)
    if args.annotation_root:
        base_cfg.annotation_root = str(args.annotation_root)
    if args.output_dir:
        base_cfg.output_dir = str(args.output_dir)

    img_root, ann_root = base_cfg.resolve_dataset_paths()
    records, _ = load_exdark_records(img_root, ann_root)
    train_recs, val_recs, test_recs, split_status = create_or_load_split_manifest(
        records,
        base_cfg.manifest_path,
        val_fraction=base_cfg.val_fraction,
        test_fraction=base_cfg.test_fraction,
        seed=base_cfg.seed,
        stratify=base_cfg.stratified_split,
    )
    print(f"Fixed split ({split_status}): train={len(train_recs)}, val={len(val_recs)}, test={len(test_recs)}")

    device, amp_enabled = base_cfg.resolve_device()
    comparison_rows: List[Dict[str, Any]] = []

    for exp_key in args.experiments:
        if exp_key not in exp_defs:
            print(f"Skipping unknown experiment '{exp_key}'")
            continue
        spec = exp_defs[exp_key]
        cfg = copy.deepcopy(base_cfg)
        cfg.experiment_name = exp_key
        cfg.run_mode = "train_fresh"
        for field_name in ("image_size", "lr", "batch_size", "epochs", "early_stopping_patience"):
            if field_name in spec:
                setattr(cfg, field_name, spec[field_name])

        if args.skip_480_on_cpu and cfg.image_size >= 480 and device.type == "cpu":
            comparison_rows.append(
                {
                    "experiment": exp_key,
                    "description": spec.get("description", ""),
                    "status": "not_run (CPU memory/time constraint for 480px)",
                    "image_size": cfg.image_size,
                    "lr": cfg.lr,
                    "batch_size": cfg.batch_size,
                    "epochs_configured": cfg.epochs,
                }
            )
            continue

        print(f"\n=== Running {exp_key}: {spec.get('description', '')} ===")
        set_seed(cfg.seed)
        train_loader, val_loader, test_loader = build_dataloaders(
            train_recs,
            val_recs,
            test_recs,
            image_size=cfg.image_size,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            pin_memory=amp_enabled,
        )
        try:
            res = run_training_pipeline(
                cfg,
                train_loader,
                val_loader,
                test_loader,
                max_train_batches=args.max_train_batches,
                max_val_batches=args.max_val_batches,
            )
            tm = res["test_metrics"]
            comparison_rows.append(
                {
                    "experiment": exp_key,
                    "description": spec.get("description", ""),
                    "status": "completed",
                    "image_size": cfg.image_size,
                    "lr": cfg.lr,
                    "batch_size": cfg.batch_size,
                    "epochs_configured": cfg.epochs,
                    "best_epoch": res["best_epoch"],
                    "test_map": tm.get("map"),
                    "test_map_50": tm.get("map_50"),
                    "test_precision": tm.get("precision@score_iou50"),
                    "test_recall": tm.get("recall@score_iou50"),
                    "test_f1": tm.get("f1@score_iou50"),
                    "checkpoint": res["best_checkpoint"],
                }
            )
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                comparison_rows.append(
                    {
                        "experiment": exp_key,
                        "description": spec.get("description", ""),
                        "status": f"oom_failed: {exc}",
                        "image_size": cfg.image_size,
                        "lr": cfg.lr,
                        "batch_size": cfg.batch_size,
                        "epochs_configured": cfg.epochs,
                    }
                )
            else:
                raise

    out_csv = Path(base_cfg.output_dir) / "experiment_comparison.csv"
    out_json = Path(base_cfg.output_dir) / "experiment_comparison.json"
    pd.DataFrame(comparison_rows).to_csv(out_csv, index=False)
    out_json.write_text(json.dumps(comparison_rows, indent=2), encoding="utf-8")
    print("\n=== Experiment Comparison Table ===")
    print(pd.DataFrame(comparison_rows).to_string(index=False))
    print(f"Saved comparison to {out_csv} and {out_json}")


if __name__ == "__main__":
    main()
