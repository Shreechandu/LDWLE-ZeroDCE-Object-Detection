"""LDWLE model architecture: Zero-DCE-inspired curve enhancer + MobileNetV3-Large SSDLite."""

from __future__ import annotations

import types
from functools import partial
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead


class ZeroDCE(nn.Module):
    """Zero-DCE-inspired self-supervised curve estimation network.

    Architecture: 4 convolutional layers predicting `3 * iterations` (default 24)
    pixel-wise RGB curve maps in [-1, 1], applied iteratively 8 times:
        I_n = I_{n-1} + A_n * (I_{n-1}^2 - I_{n-1})
    """

    def __init__(self, channels: int = 32, iterations: int = 8):
        super().__init__()
        self.channels = int(channels)
        self.iterations = int(iterations)

        self.conv1 = nn.Conv2d(3, self.channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(self.channels, self.channels, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(self.channels, self.channels, kernel_size=3, padding=1)
        self.curve_head = nn.Conv2d(self.channels, 3 * self.iterations, kernel_size=3, padding=1)

    def forward(self, image: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        was_unbatched = image.dim() == 3
        if was_unbatched:
            image = image.unsqueeze(0)

        original_shape = image.shape[-2:]
        x = F.relu(self.conv1(image))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        curves = torch.tanh(self.curve_head(x))

        if curves.shape[-2:] != original_shape:
            curves = F.interpolate(curves, size=original_shape, mode="bilinear", align_corners=False)

        enhanced = image
        for curve in curves.split(3, dim=1):
            enhanced = enhanced + curve * (enhanced.square() - enhanced)

        enhanced = enhanced.clamp(0.0, 1.0)

        if was_unbatched:
            enhanced = enhanced.squeeze(0)
            curves = curves.squeeze(0)

        return enhanced, curves

    @torch.inference_mode()
    def enhance_preserving_resolution(
        self,
        full_image: torch.Tensor,
        work_size: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict curve maps (optionally at `work_size`) and apply them at full resolution."""
        was_unbatched = full_image.dim() == 3
        img_b = full_image.unsqueeze(0) if was_unbatched else full_image
        orig_hw = img_b.shape[-2:]

        if work_size is not None and (orig_hw[0] != work_size or orig_hw[1] != work_size):
            small = F.interpolate(img_b, size=(work_size, work_size), mode="bilinear", align_corners=False)
            x = F.relu(self.conv1(small))
            x = F.relu(self.conv2(x))
            x = F.relu(self.conv3(x))
            curves_small = torch.tanh(self.curve_head(x))
            curves = F.interpolate(curves_small, size=orig_hw, mode="bilinear", align_corners=False)
        else:
            x = F.relu(self.conv1(img_b))
            x = F.relu(self.conv2(x))
            x = F.relu(self.conv3(x))
            curves = torch.tanh(self.curve_head(x))

        enhanced = img_b
        for curve in curves.split(3, dim=1):
            enhanced = enhanced + curve * (enhanced.square() - enhanced)
        enhanced = enhanced.clamp(0.0, 1.0)

        if was_unbatched:
            enhanced = enhanced.squeeze(0)
            curves = curves.squeeze(0)
        return enhanced, curves


def _device_safe_grid_default_boxes(
    self,
    grid_sizes: List[List[int]],
    image_size: List[int],
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Device-safe anchor grid generator avoiding CPU/CUDA tensor mismatches across torchvision versions."""
    outputs = []
    device = self._wh_pairs[0].device
    for k, f_k in enumerate(grid_sizes):
        if self.steps is not None:
            x_f_k = image_size[1] / self.steps[k]
            y_f_k = image_size[0] / self.steps[k]
        else:
            y_f_k, x_f_k = f_k
        sx = (torch.arange(f_k[1], device=device, dtype=dtype) + 0.5) / x_f_k
        sy = (torch.arange(f_k[0], device=device, dtype=dtype) + 0.5) / y_f_k
        yy, xx = torch.meshgrid(sy, sx, indexing="ij")
        shifts = torch.stack((xx.reshape(-1), yy.reshape(-1)), dim=-1)
        shifts = shifts[:, None, :].expand(-1, len(self._wh_pairs[k]), -1).reshape(-1, 2)
        wh = self._wh_pairs[k].to(device=device, dtype=dtype)
        if self.clip:
            wh = wh.clamp(0.0, 1.0)
        outputs.append(torch.cat((shifts, wh.repeat(f_k[0] * f_k[1], 1)), dim=1))
    return torch.cat(outputs, dim=0)


class LDWLE(nn.Module):
    """Joint Zero-DCE-inspired enhancement + MobileNetV3-Large SSDLite object detector."""

    def __init__(
        self,
        num_classes: int = 13,
        pretrained: bool = True,
        image_size: int = 320,
        enhancer_channels: int = 32,
        enhancer_iterations: int = 8,
        enhancement_mode: str = "joint",
        weights_backbone: Optional[Any] = None,
    ):
        super().__init__()
        if enhancement_mode not in {"joint", "detector_only"}:
            raise ValueError(f"Unsupported enhancement_mode={enhancement_mode!r}; expected 'joint' or 'detector_only'")

        self.num_classes = int(num_classes)
        self.image_size = int(image_size)
        self.enhancement_mode = enhancement_mode

        weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        # Keep weights_backbone=None when weights is None so reduce_tail=True matches
        # SSDLite320_MobileNet_V3_Large_Weights.DEFAULT architecture (80/480 channels)
        # and avoids downloading backbone weights when restoring from a saved checkpoint.
        self.detector = ssdlite320_mobilenet_v3_large(weights=weights, weights_backbone=weights_backbone)

        old_head = self.detector.head.classification_head
        in_channels = [
            next(layer for layer in block.modules() if isinstance(layer, nn.Conv2d)).in_channels
            for block in old_head.module_list
        ]
        anchors = self.detector.anchor_generator.num_anchors_per_location()

        self.detector.head.classification_head = SSDLiteClassificationHead(
            in_channels,
            anchors,
            self.num_classes,
            norm_layer=partial(nn.BatchNorm2d, eps=0.001, momentum=0.03),
        )

        # Ensure GeneralizedRCNNTransform honors configured image_size (e.g., 320 or 480)
        # instead of silently resizing 480px inputs back down to 320px.
        self.detector.transform.min_size = (self.image_size,)
        self.detector.transform.max_size = self.image_size
        self.detector.transform.fixed_size = (self.image_size, self.image_size)

        self.detector.anchor_generator._grid_default_boxes = types.MethodType(
            _device_safe_grid_default_boxes,
            self.detector.anchor_generator,
        )

        self.enhancer = ZeroDCE(channels=enhancer_channels, iterations=enhancer_iterations)

    def forward(
        self,
        images: Sequence[torch.Tensor],
        targets: Optional[List[Dict[str, torch.Tensor]]] = None,
        bypass_enhancer: bool = False,
    ) -> Tuple[Union[Dict[str, torch.Tensor], List[Dict[str, torch.Tensor]]], List[torch.Tensor], Optional[List[torch.Tensor]]]:
        if self.enhancement_mode == "detector_only" or bypass_enhancer:
            enhanced_images = list(images)
            curves_all = None
        else:
            shapes = {tuple(im.shape) for im in images}
            if len(shapes) == 1 and len(images) > 0:
                batch_enh, batch_curves = self.enhancer(torch.stack(list(images), dim=0))
                enhanced_images = list(batch_enh.unbind(dim=0))
                curves_all = list(batch_curves.unbind(dim=0))
            else:
                enhanced_images = []
                curves_all = []
                for im in images:
                    enh, curv = self.enhancer(im)
                    enhanced_images.append(enh)
                    curves_all.append(curv)

        if self.training:
            if targets is None:
                raise ValueError("targets must be provided during training.")
            detections = self.detector(enhanced_images, targets)
        else:
            detections = self.detector(enhanced_images)

        return detections, enhanced_images, curves_all
