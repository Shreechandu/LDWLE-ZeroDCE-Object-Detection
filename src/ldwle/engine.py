"""Joint training, validation checkpoint selection, interruption recovery, and evaluation engine."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader

from .config import LDWLEConfig, get_environment_info, set_seed
from .dataset import EXDARK_CLASSES
from .losses import enhancement_loss_components
from .metrics import evaluate_detector, per_class_dataframe
from .model import LDWLE
from .visualization import plot_training_curves


def _targets_to_device(targets: Sequence[Dict[str, torch.Tensor]], device: torch.device) -> List[Dict[str, torch.Tensor]]:
    return [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]


def _compute_batch_enh_loss(
    images: Sequence[torch.Tensor],
    enhanced_images: Sequence[torch.Tensor],
    curves_all: Sequence[torch.Tensor],
    cfg: LDWLEConfig,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    shapes = {tuple(im.shape) for im in images}
    if len(shapes) == 1 and len(images) > 0:
        orig_b = torch.stack(list(images), dim=0)
        enh_b = torch.stack(list(enhanced_images), dim=0)
        curv_b = torch.stack([c if c.dim() == 3 else c.squeeze(0) for c in curves_all], dim=0)
        loss_t, comps = enhancement_loss_components(
            orig_b,
            enh_b,
            curv_b,
            spatial_weight=cfg.spatial_weight,
            exposure_weight=cfg.exposure_weight,
            exposure_target=cfg.exposure_target,
            color_weight=cfg.color_weight,
            smooth_weight=cfg.smooth_weight,
            variant=cfg.loss_variant,
        )
        return loss_t, {k: float(v.detach().cpu()) for k, v in comps.items()}

    loss_list = []
    comp_sums = {"spatial_loss": 0.0, "exposure_loss": 0.0, "color_loss": 0.0, "smooth_loss": 0.0}
    for x, e, c in zip(images, enhanced_images, curves_all):
        l_i, comps = enhancement_loss_components(
            x.unsqueeze(0),
            e.unsqueeze(0),
            c if c.dim() == 4 else c.unsqueeze(0),
            spatial_weight=cfg.spatial_weight,
            exposure_weight=cfg.exposure_weight,
            exposure_target=cfg.exposure_target,
            color_weight=cfg.color_weight,
            smooth_weight=cfg.smooth_weight,
            variant=cfg.loss_variant,
        )
        loss_list.append(l_i)
        for k, v in comps.items():
            comp_sums[k] += float(v.detach().cpu())
    n = max(len(loss_list), 1)
    return torch.stack(loss_list).mean(), {k: v / n for k, v in comp_sums.items()}


def save_checkpoint(
    path: Path,
    *,
    model: LDWLE,
    epoch: int,
    train_loss: float,
    best_val_score: float,
    selection_metric: str,
    cfg: LDWLEConfig,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    val_metrics: Optional[Dict[str, Any]] = None,
) -> Path:
    """Persist checkpoint with complete training state and reproducibility metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "train_loss": float(train_loss),
        "best_validation_score": float(best_val_score),
        "selection_metric": selection_metric,
        "val_metrics": val_metrics or {},
        "class_names": list(EXDARK_CLASSES),
        "image_size": int(cfg.image_size),
        "enhancement_mode": cfg.enhancement_mode,
        "enhancer_channels": int(cfg.enhancer_channels),
        "enhancer_iterations": int(cfg.enhancer_iterations),
        "model_name": "ZeroDCE-inspired + MobileNetV3-Large SSDLite320",
        "config": cfg.to_dict(),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    if scaler is not None:
        payload["scaler_state_dict"] = scaler.state_dict()
    torch.save(payload, path)
    return path


def load_model_from_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
    *,
    pretrained_fallback: bool = False,
) -> Tuple[LDWLE, Dict[str, Any]]:
    """Instantiate LDWLE with exact architecture parameters stored in checkpoint."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {checkpoint_path}.\n"
            "Run training first (`run_mode='train_fresh'`) or point to a valid `.pth` checkpoint."
        )
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    image_size = int(ckpt.get("image_size", 320))
    enh_mode = ckpt.get("enhancement_mode", "joint")
    enh_ch = int(ckpt.get("enhancer_channels", 32))
    enh_it = int(ckpt.get("enhancer_iterations", 8))
    num_classes = len(ckpt.get("class_names", EXDARK_CLASSES)) + 1

    state_dict = ckpt["model_state_dict"]
    # Support legacy checkpoints created with unreduced MobileNetV3 tail (960 vs 480 channels)
    extra_w = state_dict.get("detector.backbone.extra.0.0.0.weight")
    weights_backbone = None
    if extra_w is not None and extra_w.shape[1] == 960:
        from torchvision.models.mobilenetv3 import MobileNet_V3_Large_Weights
        weights_backbone = MobileNet_V3_Large_Weights.IMAGENET1K_V1

    model = LDWLE(
        num_classes=num_classes,
        pretrained=pretrained_fallback,
        image_size=image_size,
        enhancer_channels=enh_ch,
        enhancer_iterations=enh_it,
        enhancement_mode=enh_mode,
        weights_backbone=weights_backbone,
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, ckpt


def _build_scheduler(optimizer: torch.optim.Optimizer, cfg: LDWLEConfig):
    name = (cfg.scheduler or "none").lower()
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs), eta_min=cfg.lr * 0.05)
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    return None


def _select_metric_value(val_metrics: Dict[str, Any]) -> Tuple[float, str]:
    if val_metrics.get("map") is not None:
        return float(val_metrics["map"]), "val_map"
    if val_metrics.get("fallback_map_50") is not None:
        return float(val_metrics["fallback_map_50"]), "val_fallback_map_50"
    return float(val_metrics["f1@score_iou50"]), "val_f1@score_iou50"


def run_training_pipeline(
    cfg: LDWLEConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    *,
    max_train_batches: Optional[int] = None,
    max_val_batches: Optional[int] = None,
    log_interval: int = 50,
) -> Dict[str, Any]:
    """Execute training/resumption/evaluation according to `cfg.run_mode` and return full results."""
    if cfg.run_mode not in {"train_fresh", "resume", "evaluate"}:
        raise ValueError(f"Unsupported run_mode={cfg.run_mode!r}; expected 'train_fresh', 'resume', or 'evaluate'.")

    set_seed(cfg.seed)
    cfg.ensure_dirs()
    device, amp_enabled = cfg.resolve_device()

    env_info = get_environment_info()
    (cfg.experiment_dir / "environment_info.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")
    cfg.save(cfg.experiment_dir / "experiment_config.json")

    model = LDWLE(
        num_classes=len(EXDARK_CLASSES) + 1,
        pretrained=cfg.pretrained_detector,
        image_size=cfg.image_size,
        enhancer_channels=cfg.enhancer_channels,
        enhancer_iterations=cfg.enhancer_iterations,
        enhancement_mode=cfg.enhancement_mode,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = _build_scheduler(optimizer, cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    history_path = cfg.experiment_dir / "training_history.csv"
    curves_plot_path = cfg.experiment_dir / "training_curves.png"
    history: List[Dict[str, Any]] = []
    start_epoch = 1
    best_score = -float("inf")
    selection_metric_name = "val_map"
    epochs_without_improve = 0

    if cfg.run_mode == "resume":
        if not cfg.latest_checkpoint_path.exists():
            raise FileNotFoundError(
                f"Cannot resume: latest checkpoint not found at {cfg.latest_checkpoint_path}.\n"
                "Switch `run_mode` to 'train_fresh' to start a new run."
            )
        ckpt = torch.load(cfg.latest_checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR) and cfg.epochs > scheduler.T_max:
                scheduler.T_max = max(1, cfg.epochs)
        if "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_score = float(ckpt.get("best_validation_score", -float("inf")))
        selection_metric_name = ckpt.get("selection_metric", "val_map")
        if history_path.exists():
            history = pd.read_csv(history_path).to_dict("records")
        print(f"Resuming experiment '{cfg.experiment_name}' from epoch {start_epoch} (best {selection_metric_name}={best_score:.4f})")

    elif cfg.run_mode == "evaluate":
        if not cfg.best_checkpoint_path.exists():
            raise FileNotFoundError(
                f"Cannot evaluate: best checkpoint not found at {cfg.best_checkpoint_path}.\n"
                "Run training first or copy a valid `ldwle_best.pth` into that path."
            )
        print(f"Evaluate mode: skipping training and loading best checkpoint {cfg.best_checkpoint_path}")

    if cfg.run_mode in {"train_fresh", "resume"}:
        for epoch in range(start_epoch, cfg.epochs + 1):
            model.train()
            epoch_start = time.time()
            sum_total = sum_det = sum_enh = 0.0
            comp_acc = {"spatial_loss": 0.0, "exposure_loss": 0.0, "color_loss": 0.0, "smooth_loss": 0.0}
            steps = 0

            total_batches = min(len(train_loader), max_train_batches) if max_train_batches else len(train_loader)
            for step, (images, targets) in enumerate(train_loader, start=1):
                if max_train_batches is not None and step > max_train_batches:
                    break

                dev_images = [im.to(device, non_blocking=True) for im in images]
                dev_targets = _targets_to_device(targets, device)
                optimizer.zero_grad(set_to_none=True)

                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                    det_losses, enhanced_images, curves_all = model(dev_images, dev_targets)
                    det_loss = sum(det_losses.values())
                    if cfg.enhancement_mode == "joint" and curves_all is not None:
                        enh_loss, comp_dict = _compute_batch_enh_loss(dev_images, enhanced_images, curves_all, cfg)
                        total_loss = det_loss + cfg.enh_loss_weight * enh_loss
                    else:
                        enh_loss = det_loss.new_zeros(())
                        comp_dict = {k: 0.0 for k in comp_acc}
                        total_loss = det_loss

                if not torch.isfinite(total_loss):
                    raise FloatingPointError(
                        f"Non-finite loss detected at epoch {epoch}, batch {step}: "
                        f"total={total_loss.item()}, det={det_loss.item()}, enh={enh_loss.item()}."
                    )

                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                if not torch.isfinite(grad_norm):
                    raise FloatingPointError(
                        f"Non-finite gradient norm ({grad_norm}) at epoch {epoch}, batch {step}. Training stopped safely."
                    )
                scaler.step(optimizer)
                scaler.update()

                sum_total += float(total_loss.detach().cpu())
                sum_det += float(det_loss.detach().cpu())
                sum_enh += float(enh_loss.detach().cpu())
                for k, v in comp_dict.items():
                    comp_acc[k] += v
                steps += 1

                if log_interval > 0 and (step % log_interval == 0 or step == total_batches):
                    print(
                        f"Epoch {epoch}/{cfg.epochs} | batch {step}/{total_batches} | "
                        f"total={total_loss.item():.4f} det={det_loss.item():.4f} enh={enh_loss.item():.4f}"
                    )

            avg_total = sum_total / max(steps, 1)
            avg_det = sum_det / max(steps, 1)
            avg_enh = sum_enh / max(steps, 1)
            avg_comps = {k: v / max(steps, 1) for k, v in comp_acc.items()}

            # Validation evaluation (strictly eval() + inference_mode(), no weight updates)
            val_loader_eval = val_loader
            if max_val_batches is not None:
                from itertools import islice
                val_subset = list(islice(val_loader, max_val_batches))
                val_metrics = evaluate_detector(
                    model,
                    val_subset,  # type: ignore[arg-type]
                    device,
                    score_threshold=cfg.score_threshold,
                    iou_threshold=cfg.iou_threshold,
                    max_detections_per_image=cfg.max_detections_per_image,
                )
            else:
                val_metrics = evaluate_detector(
                    model,
                    val_loader_eval,
                    device,
                    score_threshold=cfg.score_threshold,
                    iou_threshold=cfg.iou_threshold,
                    max_detections_per_image=cfg.max_detections_per_image,
                )

            current_score, selection_metric_name = _select_metric_value(val_metrics)
            current_lr = float(optimizer.param_groups[0]["lr"])

            if scheduler is not None:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(current_score)
                else:
                    scheduler.step()

            elapsed = time.time() - epoch_start
            row = {
                "epoch": epoch,
                "lr": current_lr,
                "train_loss": avg_total,
                "detection_loss": avg_det,
                "enhancement_loss": avg_enh,
                "spatial_loss": avg_comps["spatial_loss"],
                "exposure_loss": avg_comps["exposure_loss"],
                "color_loss": avg_comps["color_loss"],
                "smooth_loss": avg_comps["smooth_loss"],
                "val_map": val_metrics.get("map"),
                "val_map_50": val_metrics.get("map_50"),
                "val_precision@score_iou50": val_metrics["precision@score_iou50"],
                "val_recall@score_iou50": val_metrics["recall@score_iou50"],
                "val_f1@score_iou50": val_metrics["f1@score_iou50"],
                "val_mean_input_luma": val_metrics["mean_input_luma"],
                "val_mean_output_luma": val_metrics["mean_output_luma"],
                "epoch_seconds": elapsed,
            }
            history.append(row)
            pd.DataFrame(history).to_csv(history_path, index=False)
            plot_training_curves(history_path, curves_plot_path)

            if current_score > best_score:
                best_score = current_score
                epochs_without_improve = 0
                save_checkpoint(
                    cfg.best_checkpoint_path,
                    model=model,
                    epoch=epoch,
                    train_loss=avg_total,
                    best_val_score=best_score,
                    selection_metric=selection_metric_name,
                    cfg=cfg,
                    val_metrics={k: v for k, v in val_metrics.items() if k != "per_class"},
                )
                print(f"  -> Best validation checkpoint updated ({selection_metric_name}={best_score:.4f})")
            else:
                epochs_without_improve += 1

            save_checkpoint(
                cfg.latest_checkpoint_path,
                model=model,
                epoch=epoch,
                train_loss=avg_total,
                best_val_score=best_score,
                selection_metric=selection_metric_name,
                cfg=cfg,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                val_metrics={k: v for k, v in val_metrics.items() if k != "per_class"},
            )

            map50_str = f"{val_metrics['map_50']:.4f}" if val_metrics.get("map_50") is not None else "N/A"
            map_str = f"{val_metrics['map']:.4f}" if val_metrics.get("map") is not None else "N/A"
            print(
                f"Epoch {epoch}/{cfg.epochs} done in {elapsed:.1f}s | "
                f"train={avg_total:.4f} (det={avg_det:.4f}, enh={avg_enh:.4f}) | "
                f"val mAP={map_str} mAP50={map50_str} F1={val_metrics['f1@score_iou50']:.4f}"
            )

            if cfg.early_stopping_patience > 0 and epochs_without_improve >= cfg.early_stopping_patience:
                print(
                    f"Early stopping triggered at epoch {epoch} "
                    f"(no {selection_metric_name} improvement for {cfg.early_stopping_patience} epochs)."
                )
                break

    # Restore best validation checkpoint before final test evaluation
    best_model, best_ckpt = load_model_from_checkpoint(cfg.best_checkpoint_path, device)
    print(
        f"Loaded best validation checkpoint from epoch {best_ckpt.get('epoch')} "
        f"({best_ckpt.get('selection_metric')}={best_ckpt.get('best_validation_score')})"
    )

    test_metrics = evaluate_detector(
        best_model,
        test_loader,
        device,
        score_threshold=cfg.score_threshold,
        iou_threshold=cfg.iou_threshold,
        max_detections_per_image=cfg.max_detections_per_image,
        bypass_enhancer=False,
    )
    test_metrics["checkpoint"] = str(cfg.best_checkpoint_path)
    test_metrics["best_epoch"] = best_ckpt.get("epoch")
    test_metrics["experiment_name"] = cfg.experiment_name
    test_metrics["image_size"] = cfg.image_size
    test_metrics["seed"] = cfg.seed
    test_metrics["enhancement_mode"] = cfg.enhancement_mode

    # Save test outputs
    (cfg.experiment_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    per_class_dataframe(test_metrics).to_csv(cfg.experiment_dir / "per_class_metrics.csv", index=False)

    # Also compare detector with enhancer bypassed on identical test split (when joint mode)
    raw_vs_enh: Optional[Dict[str, Any]] = None
    if cfg.enhancement_mode == "joint":
        raw_metrics = evaluate_detector(
            best_model,
            test_loader,
            device,
            score_threshold=cfg.score_threshold,
            iou_threshold=cfg.iou_threshold,
            max_detections_per_image=cfg.max_detections_per_image,
            bypass_enhancer=True,
        )
        raw_vs_enh = {
            "raw_low_light_input": {k: v for k, v in raw_metrics.items() if k != "per_class"},
            "zerodce_enhanced_input": {k: v for k, v in test_metrics.items() if k != "per_class"},
        }
        (cfg.experiment_dir / "raw_vs_enhanced_test.json").write_text(
            json.dumps(raw_vs_enh, indent=2),
            encoding="utf-8",
        )

    return {
        "best_checkpoint": str(cfg.best_checkpoint_path),
        "best_epoch": best_ckpt.get("epoch"),
        "history": history,
        "test_metrics": test_metrics,
        "raw_vs_enhanced": raw_vs_enh,
        "environment": env_info,
    }
