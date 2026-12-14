"""Object detection evaluation: TorchMetrics COCO mAP, per-class metrics, P/R/F1, and fallback AP."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader

from .dataset import EXDARK_CLASSES, ID_TO_CLASS

try:
    from torchmetrics.detection import MeanAveragePrecision

    TORCHMETRICS_AVAILABLE = True
except Exception:
    MeanAveragePrecision = None
    TORCHMETRICS_AVAILABLE = False


def compute_iou_matrix(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> torch.Tensor:
    """Compute pairwise IoU between [N, 4] and [M, 4] xyxy tensors."""
    if boxes_a.numel() == 0 or boxes_b.numel() == 0:
        return torch.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=torch.float32)
    x1 = torch.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = torch.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = torch.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = torch.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = (x2 - x1).clamp(min=0.0) * (y2 - y1).clamp(min=0.0)
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]).clamp(min=0.0) * (boxes_a[:, 3] - boxes_a[:, 1]).clamp(min=0.0)
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]).clamp(min=0.0) * (boxes_b[:, 3] - boxes_b[:, 1]).clamp(min=0.0)
    union = (area_a[:, None] + area_b[None, :] - inter).clamp(min=1e-8)
    return inter / union


def _compute_voc_ap(recalls: List[float], precisions: List[float]) -> float:
    """All-point interpolated AP (not official multi-threshold COCO mAP)."""
    if not recalls:
        return 0.0
    mrec = [0.0] + recalls + [1.0]
    mpre = [0.0] + precisions + [0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    ap = 0.0
    for i in range(1, len(mrec)):
        if mrec[i] != mrec[i - 1]:
            ap += (mrec[i] - mrec[i - 1]) * mpre[i]
    return float(ap)


def _fallback_ap50(
    all_preds: List[Dict[str, torch.Tensor]],
    all_targets: List[Dict[str, torch.Tensor]],
    iou_threshold: float = 0.50,
    class_names: Sequence[str] = EXDARK_CLASSES,
) -> Dict[str, Any]:
    """Clearly labelled fallback AP@0.50 evaluator used only when TorchMetrics is unavailable."""
    per_class_ap: Dict[str, Optional[float]] = {}
    valid_aps: List[float] = []

    for idx, cname in enumerate(class_names, start=1):
        gt_by_img: Dict[int, torch.Tensor] = {}
        matched_by_img: Dict[int, set] = {}
        total_gt = 0
        det_records: List[Tuple[float, int, torch.Tensor]] = []

        for img_id, (p, t) in enumerate(zip(all_preds, all_targets)):
            g_mask = t["labels"] == idx
            gt_boxes = t["boxes"][g_mask]
            gt_by_img[img_id] = gt_boxes
            matched_by_img[img_id] = set()
            total_gt += int(gt_boxes.shape[0])

            p_mask = p["labels"] == idx
            for box, score in zip(p["boxes"][p_mask], p["scores"][p_mask]):
                det_records.append((float(score), img_id, box))

        if total_gt == 0:
            per_class_ap[cname] = None
            continue

        det_records.sort(key=lambda x: x[0], reverse=True)
        tps = []
        fps = []
        for _, img_id, pbox in det_records:
            gt_boxes = gt_by_img[img_id]
            if gt_boxes.shape[0] == 0:
                tps.append(0.0)
                fps.append(1.0)
                continue
            ious = compute_iou_matrix(pbox.unsqueeze(0), gt_boxes).squeeze(0)
            best_iou, best_j = torch.max(ious, dim=0)
            best_j_int = int(best_j)
            if float(best_iou) >= iou_threshold and best_j_int not in matched_by_img[img_id]:
                matched_by_img[img_id].add(best_j_int)
                tps.append(1.0)
                fps.append(0.0)
            else:
                tps.append(0.0)
                fps.append(1.0)

        tp_cum = 0.0
        fp_cum = 0.0
        recalls = []
        precisions = []
        for t_v, f_v in zip(tps, fps):
            tp_cum += t_v
            fp_cum += f_v
            recalls.append(tp_cum / total_gt)
            precisions.append(tp_cum / max(tp_cum + fp_cum, 1e-8))

        ap = _compute_voc_ap(recalls, precisions)
        per_class_ap[cname] = ap
        valid_aps.append(ap)

    mean_ap50 = float(sum(valid_aps) / len(valid_aps)) if valid_aps else 0.0
    return {
        "fallback_map_50": mean_ap50,
        "fallback_per_class_ap_50": per_class_ap,
    }


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    f = float(val.item() if isinstance(val, torch.Tensor) else val)
    return None if f < 0.0 else f


def evaluate_detector(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    score_threshold: float = 0.35,
    iou_threshold: float = 0.50,
    max_detections_per_image: int = 100,
    bypass_enhancer: bool = False,
    class_names: Sequence[str] = EXDARK_CLASSES,
    use_torchmetrics: bool = True,
) -> Dict[str, Any]:
    """Run deterministic evaluation on a DataLoader (val or test).

    Computes:
      - TorchMetrics COCO-style mAP@[0.5:0.95], mAP@0.50, mAP@0.75, scale mAPs, and per-class AP
        (or clearly labelled fallback AP@0.50 if TorchMetrics is unavailable)
      - Thresholded class-aware Precision, Recall, F1, TP, FP, FN overall and per class
      - Input vs. enhanced image mean luminance statistics
    """
    was_training = model.training
    model.eval()

    map_metric = None
    map_active = bool(use_torchmetrics and TORCHMETRICS_AVAILABLE)
    if map_active:
        try:
            map_metric = MeanAveragePrecision(
                box_format="xyxy",
                iou_type="bbox",
                class_metrics=True,
                max_detection_thresholds=[1, 10, int(max_detections_per_image)],
            )
        except Exception:
            map_metric = None
            map_active = False

    tp_total = fp_total = fn_total = 0
    cls_stats: Dict[int, Dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "support": 0})

    orig_luma_sum = 0.0
    enh_luma_sum = 0.0
    img_count = 0

    stored_preds: List[Dict[str, torch.Tensor]] = []
    stored_targets: List[Dict[str, torch.Tensor]] = []

    with torch.inference_mode():
        for images, targets in loader:
            dev_images = [im.to(device) for im in images]
            detections, enhanced_images, _ = model(dev_images, targets=None, bypass_enhancer=bypass_enhancer)

            for im_in, im_enh in zip(dev_images, enhanced_images):
                orig_luma_sum += float(im_in.detach().float().mean().cpu())
                enh_luma_sum += float(im_enh.detach().float().mean().cpu())
                img_count += 1

            preds_cpu: List[Dict[str, torch.Tensor]] = []
            targets_cpu: List[Dict[str, torch.Tensor]] = []
            for p, t in zip(detections, targets):
                scores = p["scores"].detach().cpu().float()
                boxes = p["boxes"].detach().cpu().float()
                labels = p["labels"].detach().cpu().long()

                if len(scores) > max_detections_per_image:
                    top_idx = torch.argsort(scores, descending=True)[:max_detections_per_image]
                    scores = scores[top_idx]
                    boxes = boxes[top_idx]
                    labels = labels[top_idx]

                pred_entry = {"boxes": boxes, "scores": scores, "labels": labels}
                targ_entry = {
                    "boxes": t["boxes"].detach().cpu().float(),
                    "labels": t["labels"].detach().cpu().long(),
                }
                preds_cpu.append(pred_entry)
                targets_cpu.append(targ_entry)

            if map_active and map_metric is not None:
                try:
                    map_metric.update(preds_cpu, targets_cpu)
                except Exception:
                    map_active = False
                    map_metric = None

            if not map_active:
                stored_preds.extend(preds_cpu)
                stored_targets.extend(targets_cpu)

            # Thresholded class-aware Precision / Recall / F1
            for pred_entry, targ_entry in zip(preds_cpu, targets_cpu):
                keep = pred_entry["scores"] >= score_threshold
                pb = pred_entry["boxes"][keep]
                pl = pred_entry["labels"][keep]
                ps = pred_entry["scores"][keep]

                gb = targ_entry["boxes"]
                gl = targ_entry["labels"]
                for g_lab in gl.tolist():
                    cls_stats[int(g_lab)]["support"] += 1

                matched_gt = set()
                for j in torch.argsort(ps, descending=True).tolist():
                    pred_cls = int(pl[j])
                    candidates = [k for k in range(len(gb)) if k not in matched_gt and int(gl[k]) == pred_cls]
                    if not candidates:
                        fp_total += 1
                        cls_stats[pred_cls]["fp"] += 1
                        continue
                    ious = compute_iou_matrix(pb[j].unsqueeze(0), gb[candidates]).squeeze(0)
                    best_iou, best_rel = torch.max(ious, dim=0)
                    if float(best_iou) >= iou_threshold:
                        matched_idx = candidates[int(best_rel)]
                        matched_gt.add(matched_idx)
                        tp_total += 1
                        cls_stats[pred_cls]["tp"] += 1
                    else:
                        fp_total += 1
                        cls_stats[pred_cls]["fp"] += 1

                for k in range(len(gb)):
                    if k not in matched_gt:
                        fn_total += 1
                        cls_stats[int(gl[k])]["fn"] += 1

    precision = tp_total / max(tp_total + fp_total, 1)
    recall = tp_total / max(tp_total + fn_total, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)

    per_class: Dict[str, Dict[str, Any]] = {}
    for cid, cname in enumerate(class_names, start=1):
        st = cls_stats[cid]
        c_tp, c_fp, c_fn = st["tp"], st["fp"], st["fn"]
        c_p = c_tp / max(c_tp + c_fp, 1)
        c_r = c_tp / max(c_tp + c_fn, 1)
        c_f1 = 2.0 * c_p * c_r / max(c_p + c_r, 1e-12)
        per_class[cname] = {
            "class_id": cid,
            "support": st["support"],
            "tp": c_tp,
            "fp": c_fp,
            "fn": c_fn,
            "precision@score_iou50": round(c_p, 6),
            "recall@score_iou50": round(c_r, 6),
            "f1@score_iou50": round(c_f1, 6),
            "map": None,
        }

    result: Dict[str, Any] = {
        "num_images": img_count,
        "score_threshold": float(score_threshold),
        "iou_threshold": float(iou_threshold),
        "max_detections_per_image": int(max_detections_per_image),
        "bypass_enhancer": bool(bypass_enhancer),
        "TP": int(tp_total),
        "FP": int(fp_total),
        "FN": int(fn_total),
        "precision@score_iou50": float(precision),
        "recall@score_iou50": float(recall),
        "f1@score_iou50": float(f1),
        "mean_input_luma": float(orig_luma_sum / max(img_count, 1)),
        "mean_output_luma": float(enh_luma_sum / max(img_count, 1)),
    }

    if map_active and map_metric is not None:
        try:
            tm = map_metric.compute()
            result.update(
                {
                    "map": _safe_float(tm.get("map")),
                    "map_50": _safe_float(tm.get("map_50")),
                    "map_75": _safe_float(tm.get("map_75")),
                    "map_small": _safe_float(tm.get("map_small")),
                    "map_medium": _safe_float(tm.get("map_medium")),
                    "map_large": _safe_float(tm.get("map_large")),
                    "mar_1": _safe_float(tm.get("mar_1")),
                    "mar_10": _safe_float(tm.get("mar_10")),
                    "mar_100": _safe_float(tm.get("mar_100")),
                    "map_source": "torchmetrics.detection.MeanAveragePrecision",
                }
            )
            cls_ids = tm.get("classes")
            cls_maps = tm.get("map_per_class")
            if cls_ids is not None and cls_maps is not None:
                id_list = cls_ids.reshape(-1).tolist()
                map_list = cls_maps.reshape(-1).tolist()
                for cid_val, m_val in zip(id_list, map_list):
                    cid_int = int(cid_val)
                    if cid_int in ID_TO_CLASS:
                        cname = ID_TO_CLASS[cid_int]
                        if cname in per_class:
                            per_class[cname]["map"] = None if float(m_val) < 0.0 else float(m_val)
        except Exception as exc:
            map_active = False
            result["torchmetrics_error"] = f"{type(exc).__name__}: {exc}"

    if not map_active:
        if not stored_preds:
            # Edge case: TorchMetrics failed during compute after update
            result["map_source"] = "unavailable (custom P/R/F1 only)"
        else:
            fb = _fallback_ap50(stored_preds, stored_targets, iou_threshold=iou_threshold, class_names=class_names)
            result["fallback_map_50"] = fb["fallback_map_50"]
            result["map_source"] = "fallback_ap_50 (not official COCO mAP)"
            for cname, ap_val in fb["fallback_per_class_ap_50"].items():
                if cname in per_class:
                    per_class[cname]["fallback_ap_50"] = ap_val

    result["per_class"] = per_class

    if was_training:
        model.train()

    return result


def per_class_dataframe(metrics_dict: Dict[str, Any]) -> pd.DataFrame:
    """Convert `metrics_dict['per_class']` into a clean DataFrame."""
    rows = []
    for cname, stats in metrics_dict.get("per_class", {}).items():
        rows.append({"class_name": cname, **stats})
    return pd.DataFrame(rows)
