"""LDWLE: Self-Supervised Driven Low-Light Object Detection Framework.

Preserves the Zero-DCE-inspired enhancement + MobileNetV3-Large SSDLite320
detection pipeline on the 12-class ExDark dataset while providing portable
dataset handling, joint training with validation-based checkpointing,
standard TorchMetrics mAP evaluation, controlled experiments, and a FastAPI demo.
"""

from .config import LDWLEConfig, detect_environment, get_environment_info, set_seed
from .dataset import (
    EXDARK_CLASSES,
    CLASS_TO_ID,
    ID_TO_CLASS,
    DatasetReport,
    ExDarkDataset,
    collate_fn,
    create_or_load_split_manifest,
    load_exdark_records,
)
from .losses import (
    color_loss,
    enhancement_loss,
    enhancement_loss_components,
    exposure_loss,
    smooth_loss,
    spatial_loss,
)
from .model import LDWLE, ZeroDCE

__all__ = [
    "LDWLEConfig",
    "detect_environment",
    "get_environment_info",
    "set_seed",
    "EXDARK_CLASSES",
    "CLASS_TO_ID",
    "ID_TO_CLASS",
    "DatasetReport",
    "ExDarkDataset",
    "collate_fn",
    "create_or_load_split_manifest",
    "load_exdark_records",
    "color_loss",
    "enhancement_loss",
    "enhancement_loss_components",
    "exposure_loss",
    "smooth_loss",
    "spatial_loss",
    "LDWLE",
    "ZeroDCE",
]
