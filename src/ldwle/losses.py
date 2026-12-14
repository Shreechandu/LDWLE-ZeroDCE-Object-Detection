"""Zero-DCE-inspired self-supervised enhancement loss functions."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F


def _ensure_bchw(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dim() == 3:
        return tensor.unsqueeze(0)
    if tensor.dim() != 4:
        raise ValueError(f"Expected 3D or 4D tensor, got shape {tuple(tensor.shape)}")
    return tensor


def spatial_loss(
    enhanced: torch.Tensor,
    original: torch.Tensor,
    variant: str = "notebook_l1",
) -> torch.Tensor:
    """Spatial consistency loss preserving local structural contrast across 4x4 patches."""
    enh = _ensure_bchw(enhanced).float()
    orig = _ensure_bchw(original).float()

    k = min(4, enh.shape[-2], enh.shape[-1])
    if k < 1:
        return enh.new_zeros(())

    a = F.avg_pool2d(enh.mean(dim=1, keepdim=True), kernel_size=k, stride=k)
    b = F.avg_pool2d(orig.mean(dim=1, keepdim=True), kernel_size=k, stride=k)

    diff_h = (a[:, :, :, 1:] - a[:, :, :, :-1]) - (b[:, :, :, 1:] - b[:, :, :, :-1])
    diff_v = (a[:, :, 1:, :] - a[:, :, :-1, :]) - (b[:, :, 1:, :] - b[:, :, :-1, :])

    if variant == "zerodce_l2":
        # Guo et al. (CVPR 2020) L_spa sums squared neighbor differences across 4 directions (2 * (h^2 + v^2))
        return 2.0 * (diff_h.square().mean() + diff_v.square().mean())
    return diff_h.abs().mean() + diff_v.abs().mean()


def exposure_loss(
    enhanced: torch.Tensor,
    target: float = 0.6,
) -> torch.Tensor:
    """Exposure control loss pulling 16x16 local region brightness toward well-exposed target."""
    enh = _ensure_bchw(enhanced).float()
    k = min(16, enh.shape[-2], enh.shape[-1])
    if k < 1:
        return enh.new_zeros(())
    pooled = F.avg_pool2d(enh.mean(dim=1, keepdim=True), kernel_size=k, stride=k)
    return (pooled - float(target)).square().mean()


def color_loss(enhanced: torch.Tensor) -> torch.Tensor:
    """Color constancy loss based on the Gray-World hypothesis across RGB channels."""
    enh = _ensure_bchw(enhanced).float()
    means = enh.mean(dim=(2, 3))
    r, g, b = means[:, 0], means[:, 1], means[:, 2]
    return ((r - g).square() + (r - b).square() + (g - b).square()).mean()


def smooth_loss(
    curves: torch.Tensor,
    variant: str = "notebook_l1",
) -> torch.Tensor:
    """Illumination/curve-map total variation smoothness loss."""
    c = _ensure_bchw(curves).float()
    if c.shape[-2] < 2 or c.shape[-1] < 2:
        return c.new_zeros(())
    dy = c[:, :, 1:, :] - c[:, :, :-1, :]
    dx = c[:, :, :, 1:] - c[:, :, :, :-1]
    if variant == "zerodce_l2":
        return dy.square().mean() + dx.square().mean()
    return dy.abs().mean() + dx.abs().mean()


def enhancement_loss_components(
    original: torch.Tensor,
    enhanced: torch.Tensor,
    curves: torch.Tensor,
    *,
    spatial_weight: float = 10.0,
    exposure_weight: float = 10.0,
    exposure_target: float = 0.6,
    color_weight: float = 5.0,
    smooth_weight: float = 20.0,
    variant: str = "notebook_l1",
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute weighted Zero-DCE enhancement loss and return individual component tensors."""
    l_spa = spatial_loss(enhanced, original, variant=variant)
    l_exp = exposure_loss(enhanced, target=exposure_target)
    l_col = color_loss(enhanced)
    l_tv = smooth_loss(curves, variant=variant)

    total = (
        float(spatial_weight) * l_spa
        + float(color_weight) * l_col
        + float(exposure_weight) * l_exp
        + float(smooth_weight) * l_tv
    )
    components = {
        "spatial_loss": l_spa,
        "exposure_loss": l_exp,
        "color_loss": l_col,
        "smooth_loss": l_tv,
    }
    return total, components


def enhancement_loss(
    original: torch.Tensor,
    enhanced: torch.Tensor,
    curves: torch.Tensor,
    *,
    spatial_weight: float = 10.0,
    exposure_weight: float = 10.0,
    exposure_target: float = 0.6,
    color_weight: float = 5.0,
    smooth_weight: float = 20.0,
    variant: str = "notebook_l1",
) -> torch.Tensor:
    """Compute total Zero-DCE-inspired self-supervised enhancement loss."""
    total, _ = enhancement_loss_components(
        original,
        enhanced,
        curves,
        spatial_weight=spatial_weight,
        exposure_weight=exposure_weight,
        exposure_target=exposure_target,
        color_weight=color_weight,
        smooth_weight=smooth_weight,
        variant=variant,
    )
    return total
