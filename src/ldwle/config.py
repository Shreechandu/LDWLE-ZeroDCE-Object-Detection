"""Configuration, environment detection, portability, and reproducibility helpers."""

from __future__ import annotations

import json
import os
import platform
import random
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml

EXDARK_CLASS_NAMES: List[str] = [
    "Bicycle",
    "Boat",
    "Bottle",
    "Bus",
    "Car",
    "Cat",
    "Chair",
    "Cup",
    "Dog",
    "Motorbike",
    "People",
    "Table",
]


def detect_environment() -> str:
    """Detect whether code is running on Kaggle, Google Colab, or local machine."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/input").exists():
        return "kaggle"
    if "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ or Path("/content").exists():
        return "colab"
    return "local"


def default_output_dir(env: Optional[str] = None) -> Path:
    """Choose a sensible default output directory for the detected environment."""
    env = env or detect_environment()
    if env == "kaggle" and Path("/kaggle/working").exists():
        return Path("/kaggle/working/ldwle_outputs")
    if env == "colab" and Path("/content").exists():
        return Path("/content/ldwle_outputs")
    return Path.cwd() / "outputs"


def _is_ignored_path(path: Path) -> bool:
    return any(part == "__MACOSX" or part.startswith("._") for part in path.parts)


def _looks_like_exdark_images(folder: Path) -> bool:
    if not folder.is_dir() or _is_ignored_path(folder):
        return False
    expected = {c.casefold() for c in EXDARK_CLASS_NAMES}
    subdirs = {d.name.casefold() for d in folder.iterdir() if d.is_dir() and not _is_ignored_path(d)}
    if len(expected & subdirs) >= 3:
        # Confirm at least one image exists inside matched class folders
        img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        for d in folder.iterdir():
            if d.is_dir() and d.name.casefold() in expected:
                for f in d.iterdir():
                    if f.is_file() and not f.name.startswith("._") and f.suffix.lower() in img_exts:
                        return True
    return False


def _looks_like_exdark_annotations(folder: Path) -> bool:
    if not folder.is_dir() or _is_ignored_path(folder):
        return False
    expected = {c.casefold() for c in EXDARK_CLASS_NAMES}
    subdirs = {d.name.casefold() for d in folder.iterdir() if d.is_dir() and not _is_ignored_path(d)}
    if len(expected & subdirs) >= 3:
        for d in folder.iterdir():
            if d.is_dir() and d.name.casefold() in expected:
                for f in d.iterdir():
                    if f.is_file() and not f.name.startswith("._") and f.name.lower().endswith(".txt"):
                        return True
    return False


def _candidate_search_roots() -> List[Path]:
    roots = []
    for p in [
        Path("/kaggle/input"),
        Path("/content"),
        Path("/content/drive/MyDrive"),
        Path.cwd(),
        Path.cwd().parent,
        Path.cwd() / "data",
        Path.cwd() / "exdark_data",
        Path.cwd().parent / "exdark_data",
    ]:
        if p.exists() and p not in roots:
            roots.append(p)
    return roots


def auto_discover_dataset() -> Tuple[Optional[Path], Optional[Path]]:
    """Safely search standard roots for ExDark image and annotation directories.

    Never picks arbitrary directories: a directory must match the ExDark 12-class
    structure and contain valid image or `.txt` annotation files.
    """
    image_root: Optional[Path] = None
    annotation_root: Optional[Path] = None

    for root in _candidate_search_roots():
        # Breadth-first shallow search (depth <= 4) to avoid scanning huge home directories
        queue: List[Tuple[Path, int]] = [(root, 0)]
        while queue:
            cur, depth = queue.pop(0)
            if _is_ignored_path(cur) or cur.name.startswith("."):
                continue
            if image_root is None and _looks_like_exdark_images(cur):
                image_root = cur
            if annotation_root is None and _looks_like_exdark_annotations(cur):
                annotation_root = cur
            if image_root is not None and annotation_root is not None:
                return image_root, annotation_root
            if depth < 4:
                try:
                    for child in sorted(cur.iterdir()):
                        if child.is_dir() and not _is_ignored_path(child) and not child.name.startswith("."):
                            queue.append((child, depth + 1))
                except OSError:
                    continue
    return image_root, annotation_root


def format_dataset_help(missing_kind: str, env: Optional[str] = None) -> str:
    """Return actionable environment-specific instructions when dataset paths are missing."""
    env = env or detect_environment()
    base = (
        f"ExDark {missing_kind} directory was not found or is empty.\n"
        "Please provide the ExDark dataset manually (never downloaded from unverified sources).\n"
    )
    if env == "kaggle":
        return (
            base
            + "Kaggle setup:\n"
            "  1. Click 'Add Input' in your Kaggle Notebook and attach both the ExDark images dataset\n"
            "     and the ExDark BBGT annotations dataset.\n"
            "  2. Set IMAGE_ROOT and ANNOTATION_ROOT in Configuration (or LDWLE_IMAGE_ROOT / LDWLE_ANNOTATION_ROOT),\n"
            "     e.g. Path('/kaggle/input/<dataset-owner>/ex-dark/ExDark')."
        )
    if env == "colab":
        return (
            base
            + "Google Colab setup:\n"
            "  1. Mount Google Drive (`drive.mount('/content/drive')`) or upload/extract ExDark under /content/exdark_data.\n"
            "  2. Set IMAGE_ROOT = Path('/content/.../ExDark') and ANNOTATION_ROOT = Path('/content/.../ExDark_Anno')."
        )
    return (
        base
        + "Local computer setup (Windows/Linux):\n"
        "  1. Extract ExDark images (folders Bicycle..Table) and BBGT annotations (folders Bicycle..Table).\n"
        "  2. Pass --image-root / --annotation-root to CLI scripts, edit config.yaml,\n"
        "     or set environment variables LDWLE_IMAGE_ROOT and LDWLE_ANNOTATION_ROOT."
    )


def validate_dataset_paths(image_root: Optional[Path], annotation_root: Optional[Path]) -> Tuple[Path, Path]:
    """Validate that both image and annotation directories exist and contain relevant files."""
    env = detect_environment()
    if image_root is None or not Path(image_root).exists():
        raise FileNotFoundError(format_dataset_help("image", env))
    image_root = Path(image_root)
    if not _looks_like_exdark_images(image_root):
        # Allow flat/custom subset folder if it contains images
        has_img = any(
            p.is_file() and not _is_ignored_path(p) and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            for p in image_root.rglob("*")
        )
        if not has_img:
            raise FileNotFoundError(
                f"Image folder exists ({image_root}) but contains no valid image files.\n"
                + format_dataset_help("image", env)
            )

    if annotation_root is None or not Path(annotation_root).exists():
        raise FileNotFoundError(format_dataset_help("annotation", env))
    annotation_root = Path(annotation_root)
    has_txt = any(
        p.is_file() and not _is_ignored_path(p) and p.name.lower().endswith(".txt")
        for p in annotation_root.rglob("*")
    )
    if not has_txt:
        raise FileNotFoundError(
            f"Annotation folder exists ({annotation_root}) but contains no `.txt` annotation files.\n"
            + format_dataset_help("annotation", env)
        )
    return image_root.resolve(), annotation_root.resolve()


def set_seed(seed: int = 42) -> None:
    """Set deterministic random seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_environment_info() -> Dict[str, Any]:
    """Collect runtime device and package versions for experiment reproducibility."""
    import torchvision

    try:
        import torchmetrics

        tm_version = torchmetrics.__version__
    except Exception:
        tm_version = "not installed"

    try:
        import PIL

        pil_version = PIL.__version__
    except Exception:
        pil_version = "unknown"

    try:
        import fastapi

        fastapi_version = fastapi.__version__
    except Exception:
        fastapi_version = "not installed"

    cuda_avail = torch.cuda.is_available()
    return {
        "environment": detect_environment(),
        "os": f"{platform.system()} {platform.release()}",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "torchmetrics": tm_version,
        "pillow": pil_version,
        "fastapi": fastapi_version,
        "cuda_available": cuda_avail,
        "device_name": torch.cuda.get_device_name(0) if cuda_avail else "CPU",
    }


@dataclass
class LDWLEConfig:
    """Complete configuration object for dataset, model, training, evaluation, and API."""

    # Paths
    image_root: Optional[str] = None
    annotation_root: Optional[str] = None
    output_dir: str = "./outputs"
    split_manifest: Optional[str] = None

    # Reproducibility
    seed: int = 42

    # Dataset
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    stratified_split: bool = True
    num_workers: int = 2
    classes: List[str] = field(default_factory=lambda: list(EXDARK_CLASS_NAMES))

    # Model
    image_size: int = 320
    enhancer_channels: int = 32
    enhancer_iterations: int = 8
    pretrained_detector: bool = True
    enhancement_mode: str = "joint"  # "joint" or "detector_only"

    # Losses
    enh_loss_weight: float = 0.01
    spatial_weight: float = 10.0
    exposure_weight: float = 10.0
    exposure_target: float = 0.6
    color_weight: float = 5.0
    smooth_weight: float = 20.0
    loss_variant: str = "notebook_l1"  # "notebook_l1" or "zerodce_l2"

    # Training
    run_mode: str = "train_fresh"  # "train_fresh", "resume", or "evaluate"
    experiment_name: str = "baseline_exp_a"
    epochs: int = 10
    batch_size: int = 4
    lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip_norm: float = 5.0
    use_amp: bool = True
    scheduler: str = "cosine"
    early_stopping_patience: int = 0

    # Evaluation
    score_threshold: float = 0.35
    iou_threshold: float = 0.50
    max_detections_per_image: int = 100

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    default_confidence: float = 0.35

    @property
    def experiment_dir(self) -> Path:
        return Path(self.output_dir) / "experiments" / self.experiment_name

    @property
    def checkpoint_dir(self) -> Path:
        return self.experiment_dir / "checkpoints"

    @property
    def best_checkpoint_path(self) -> Path:
        return self.checkpoint_dir / "ldwle_best.pth"

    @property
    def latest_checkpoint_path(self) -> Path:
        return self.checkpoint_dir / "ldwle_latest.pth"

    @property
    def manifest_path(self) -> Path:
        if self.split_manifest:
            return Path(self.split_manifest)
        return Path(self.output_dir) / "split_manifest.json"

    def resolve_device(self) -> Tuple[torch.device, bool]:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp_active = bool(self.use_amp and device.type == "cuda")
        return device, amp_active

    def resolve_dataset_paths(self) -> Tuple[Path, Path]:
        img_env = os.environ.get("LDWLE_IMAGE_ROOT")
        ann_env = os.environ.get("LDWLE_ANNOTATION_ROOT")
        img_p = Path(img_env) if img_env else (Path(self.image_root) if self.image_root else None)
        ann_p = Path(ann_env) if ann_env else (Path(self.annotation_root) if self.annotation_root else None)

        if img_p is None or ann_p is None:
            disc_img, disc_ann = auto_discover_dataset()
            if img_p is None:
                img_p = disc_img
            if ann_p is None:
                ann_p = disc_ann

        resolved_img, resolved_ann = validate_dataset_paths(img_p, ann_p)
        self.image_root = str(resolved_img)
        self.annotation_root = str(resolved_ann)
        return resolved_img, resolved_ann

    def ensure_dirs(self) -> None:
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        (self.experiment_dir / "predictions").mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_yaml(cls, yaml_path: Path) -> "LDWLEConfig":
        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
        cfg = cls()
        paths = raw.get("paths", {})
        if paths.get("image_root") is not None:
            cfg.image_root = paths["image_root"]
        if paths.get("annotation_root") is not None:
            cfg.annotation_root = paths["annotation_root"]
        if os.environ.get("LDWLE_OUTPUT_DIR"):
            cfg.output_dir = os.environ["LDWLE_OUTPUT_DIR"]
        elif paths.get("output_dir") is not None:
            cfg.output_dir = paths["output_dir"]
        if paths.get("split_manifest") is not None:
            cfg.split_manifest = paths["split_manifest"]

        if "seed" in raw:
            cfg.seed = int(raw["seed"])

        for section_name in ("dataset", "model", "losses", "training", "evaluation"):
            section = raw.get(section_name, {})
            for k, v in section.items():
                if hasattr(cfg, k):
                    setattr(cfg, k, v)

        api = raw.get("api", {})
        if "host" in api:
            cfg.api_host = str(api["host"])
        if "port" in api:
            cfg.api_port = int(api["port"])
        if "default_confidence" in api:
            cfg.default_confidence = float(api["default_confidence"])

        return cfg
