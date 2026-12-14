"""ExDark dataset loading, BBGT parsing, validation, statistics, and portable splitting."""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from .config import EXDARK_CLASS_NAMES

ImageFile.LOAD_TRUNCATED_IMAGES = True

EXDARK_CLASSES: List[str] = list(EXDARK_CLASS_NAMES)
# Background MUST be class ID 0 for torchvision SSDLite; foreground classes are 1..12.
CLASS_TO_ID: Dict[str, int] = {name.casefold(): idx + 1 for idx, name in enumerate(EXDARK_CLASSES)}
ID_TO_CLASS: Dict[int, str] = {idx + 1: name for idx, name in enumerate(EXDARK_CLASSES)}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class DatasetReport:
    """Summary of ExDark annotation parsing and dataset integrity verification."""

    image_root: str
    annotation_root: str
    images_indexed: int = 0
    annotation_files: int = 0
    valid_image_annotation_pairs: int = 0
    unmatched_annotations: int = 0
    empty_annotation_files: int = 0
    corrupt_images: int = 0
    valid_boxes: int = 0
    invalid_box_lines: int = 0
    unknown_classes: Dict[str, int] = field(default_factory=dict)
    class_box_counts: Dict[str, int] = field(default_factory=dict)
    class_image_counts: Dict[str, int] = field(default_factory=dict)
    duplicate_matches: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def format_summary(self) -> str:
        lines = [
            "=== ExDark Dataset Verification Report ===",
            f"Image root:                 {self.image_root}",
            f"Annotation root:            {self.annotation_root}",
            f"Images indexed:             {self.images_indexed}",
            f"Annotation files found:     {self.annotation_files}",
            f"Valid image-anno pairs:     {self.valid_image_annotation_pairs}",
            f"Unmatched annotation files: {self.unmatched_annotations}",
            f"Empty/no-valid-box files:   {self.empty_annotation_files}",
            f"Corrupt/unreadable images:  {self.corrupt_images}",
            f"Valid bounding boxes:       {self.valid_boxes}",
            f"Invalid box lines skipped:  {self.invalid_box_lines}",
            f"Unknown classes:            {self.unknown_classes if self.unknown_classes else 'None'}",
            "",
            "Boxes & Images per Class (ID 1..12, 0=background):",
        ]
        for cls_name in EXDARK_CLASSES:
            cid = CLASS_TO_ID[cls_name.casefold()]
            b_cnt = self.class_box_counts.get(cls_name, 0)
            i_cnt = self.class_image_counts.get(cls_name, 0)
            lines.append(f"  [{cid:2d}] {cls_name:<10s}: {b_cnt:5d} boxes across {i_cnt:4d} primary-folder images")
        return "\n".join(lines)


def _is_hidden_or_macos(path: Path) -> bool:
    return any(part == "__MACOSX" or part.startswith("._") for part in path.parts)


def _index_images(image_root: Path) -> Tuple[Dict[Tuple[str, str], List[Path]], Dict[str, List[Path]], int]:
    by_cat_stem: Dict[Tuple[str, str], List[Path]] = defaultdict(list)
    by_stem: Dict[str, List[Path]] = defaultdict(list)
    total = 0
    for p in sorted(image_root.rglob("*")):
        if not p.is_file() or _is_hidden_or_macos(p):
            continue
        if p.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        cat = p.parent.name.casefold()
        stem = p.stem.casefold()
        by_cat_stem[(cat, stem)].append(p)
        by_stem[stem].append(p)
        total += 1
    return by_cat_stem, by_stem, total


def _strip_annotation_stem(ann_name: str) -> str:
    """Convert `2015_06098.jpg.txt` or `2015_06098.txt` to lowercase stem `2015_06098`."""
    base = ann_name[:-4] if ann_name.lower().endswith(".txt") else ann_name
    return Path(base).stem.casefold()


def parse_bbgt_file(
    ann_path: Path,
    img_width: int,
    img_height: int,
    class_to_id: Dict[str, int] = CLASS_TO_ID,
) -> Tuple[List[List[float]], List[int], int, Counter]:
    """Parse one ExDark BBGT `.txt` annotation file and clip boxes to image bounds."""
    boxes: List[List[float]] = []
    labels: List[int] = []
    invalid_lines = 0
    unknown: Counter = Counter()

    text = ann_path.read_text(encoding="utf-8", errors="replace")
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%") or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 5:
            invalid_lines += 1
            continue

        cls_key = parts[0].strip().casefold()
        if cls_key not in class_to_id:
            unknown[parts[0].strip()] += 1
            continue

        try:
            x, y, box_w, box_h = map(float, parts[1:5])
        except ValueError:
            invalid_lines += 1
            continue

        if not all(math.isfinite(v) for v in (x, y, box_w, box_h)) or box_w <= 0 or box_h <= 0:
            invalid_lines += 1
            continue

        x1 = max(0.0, min(x, float(img_width)))
        y1 = max(0.0, min(y, float(img_height)))
        x2 = max(0.0, min(x + box_w, float(img_width)))
        y2 = max(0.0, min(y + box_h, float(img_height)))

        if x2 <= x1 or y2 <= y1:
            invalid_lines += 1
            continue

        boxes.append([x1, y1, x2, y2])
        labels.append(class_to_id[cls_key])

    return boxes, labels, invalid_lines, unknown


def load_exdark_records(
    image_root: Path,
    annotation_root: Path,
    verify_images: bool = False,
) -> Tuple[List[Dict[str, Any]], DatasetReport]:
    """Load and validate ExDark image-annotation pairs with full diagnostics."""
    image_root = Path(image_root).resolve()
    annotation_root = Path(annotation_root).resolve()

    by_cat_stem, by_stem, total_images = _index_images(image_root)
    ann_files = sorted(
        p for p in annotation_root.rglob("*")
        if p.is_file() and not _is_hidden_or_macos(p) and p.name.lower().endswith(".txt")
    )

    report = DatasetReport(
        image_root=str(image_root),
        annotation_root=str(annotation_root),
        images_indexed=total_images,
        annotation_files=len(ann_files),
    )

    records: List[Dict[str, Any]] = []
    unknown_counter: Counter = Counter()
    box_counts: Counter = Counter()
    img_counts: Counter = Counter()
    seen_rel_paths = set()

    for ann_path in ann_files:
        cat_key = ann_path.parent.name.casefold()
        stem_key = _strip_annotation_stem(ann_path.name)

        candidates = by_cat_stem.get((cat_key, stem_key), [])
        if not candidates:
            # Fallback when annotation directory is flat or differently cased
            candidates = by_stem.get(stem_key, [])
        if not candidates:
            report.unmatched_annotations += 1
            continue

        if len(candidates) > 1:
            report.duplicate_matches += 1
        img_path = candidates[0]

        try:
            with Image.open(img_path) as im:
                width, height = im.size
                if verify_images:
                    im.verify()
        except Exception:
            report.corrupt_images += 1
            continue

        if width <= 0 or height <= 0:
            report.corrupt_images += 1
            continue

        boxes, labels, invalid_cnt, unknown = parse_bbgt_file(ann_path, width, height)
        report.invalid_box_lines += invalid_cnt
        unknown_counter.update(unknown)

        if not boxes:
            report.empty_annotation_files += 1
            continue

        rel_path = img_path.relative_to(image_root).as_posix()
        if rel_path in seen_rel_paths:
            continue
        seen_rel_paths.add(rel_path)

        primary_cat = img_path.parent.name
        # Canonicalize primary category casing if matching EXDARK_CLASSES
        for cname in EXDARK_CLASSES:
            if cname.casefold() == primary_cat.casefold():
                primary_cat = cname
                break

        for lab in labels:
            box_counts[ID_TO_CLASS[lab]] += 1
        img_counts[primary_cat] += 1
        report.valid_boxes += len(boxes)

        records.append(
            {
                "rel_path": rel_path,
                "image_path": str(img_path),
                "annotation_path": str(ann_path),
                "category": primary_cat,
                "width": int(width),
                "height": int(height),
                "boxes": boxes,
                "labels": labels,
            }
        )

    report.valid_image_annotation_pairs = len(records)
    report.unknown_classes = dict(unknown_counter)
    report.class_box_counts = {c: box_counts.get(c, 0) for c in EXDARK_CLASSES}
    report.class_image_counts = {c: img_counts.get(c, 0) for c in EXDARK_CLASSES}

    if not records:
        raise RuntimeError(
            "No valid ExDark image-annotation pairs were matched.\n"
            f"Checked IMAGE_ROOT={image_root} ({total_images} images) and "
            f"ANNOTATION_ROOT={annotation_root} ({len(ann_files)} `.txt` files)."
        )

    return records, report


def _normalize_manifest_entry(entry: str) -> str:
    """Convert either a relative path or an old Kaggle absolute path into a tail key."""
    norm = entry.replace("\\", "/")
    parts = [p for p in norm.split("/") if p]
    if len(parts) >= 2:
        return f"{parts[-2]}/{parts[-1]}".casefold()
    return norm.casefold()


def create_or_load_split_manifest(
    records: List[Dict[str, Any]],
    manifest_path: Path,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
    stratify: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """Create or reuse a portable, deterministic train/val/test split manifest.

    Stores POSIX relative paths (`rel_path`) so the manifest works identically
    across Kaggle, Google Colab, Windows, and Linux environments.
    """
    manifest_path = Path(manifest_path)
    by_rel = {r["rel_path"]: r for r in records}
    by_tail = {f"{Path(r['rel_path']).parent.name}/{Path(r['rel_path']).name}".casefold(): r for r in records}

    if manifest_path.exists():
        try:
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            tr_keys = saved.get("train", [])
            va_keys = saved.get("val", [])
            te_keys = saved.get("test", [])

            def _resolve_list(keys: Sequence[str]) -> Optional[List[Dict[str, Any]]]:
                out = []
                for k in keys:
                    if k in by_rel:
                        out.append(by_rel[k])
                    else:
                        tail = _normalize_manifest_entry(k)
                        if tail in by_tail:
                            out.append(by_tail[tail])
                        else:
                            return None
                return out

            tr_res = _resolve_list(tr_keys)
            va_res = _resolve_list(va_keys)
            te_res = _resolve_list(te_keys)
            if tr_res and va_res and te_res:
                tr_set = {r["rel_path"] for r in tr_res}
                va_set = {r["rel_path"] for r in va_res}
                te_set = {r["rel_path"] for r in te_res}
                if (
                    not (tr_set & va_set)
                    and not (tr_set & te_set)
                    and not (va_set & te_set)
                    and (tr_set | va_set | te_set) == set(by_rel.keys())
                ):
                    return tr_res, va_res, te_res, "reused"
        except Exception:
            pass

    rng = random.Random(seed)
    train_records: List[Dict[str, Any]] = []
    val_records: List[Dict[str, Any]] = []
    test_records: List[Dict[str, Any]] = []

    if stratify:
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in records:
            groups[r["category"]].append(r)
        for cat in sorted(groups.keys()):
            items = sorted(groups[cat], key=lambda x: x["rel_path"])
            rng.shuffle(items)
            n = len(items)
            if n >= 3:
                n_test = max(1, int(round(n * test_fraction)))
                n_val = max(1, int(round(n * val_fraction)))
                if n_test + n_val >= n:
                    n_test = 1
                    n_val = 1
            elif n == 2:
                n_test, n_val = 0, 1
            else:
                n_test, n_val = 0, 0
            test_records.extend(items[:n_test])
            val_records.extend(items[n_test : n_test + n_val])
            train_records.extend(items[n_test + n_val :])
        rng.shuffle(train_records)
        rng.shuffle(val_records)
        rng.shuffle(test_records)
    else:
        shuffled = sorted(records, key=lambda x: x["rel_path"])
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_test = max(1, int(n * test_fraction))
        n_val = max(1, int(n * val_fraction))
        if n_test + n_val >= n:
            raise ValueError("Validation and test fractions leave zero training images.")
        test_records = shuffled[:n_test]
        val_records = shuffled[n_test : n_test + n_val]
        train_records = shuffled[n_test + n_val :]

    tr_set = {r["rel_path"] for r in train_records}
    va_set = {r["rel_path"] for r in val_records}
    te_set = {r["rel_path"] for r in test_records}
    assert not (tr_set & va_set) and not (tr_set & te_set) and not (va_set & te_set)
    assert (tr_set | va_set | te_set) == set(by_rel.keys())

    manifest_payload = {
        "seed": seed,
        "stratified": stratify,
        "val_fraction": val_fraction,
        "test_fraction": test_fraction,
        "counts": {
            "train": len(train_records),
            "val": len(val_records),
            "test": len(test_records),
            "total": len(records),
        },
        "train": [r["rel_path"] for r in train_records],
        "val": [r["rel_path"] for r in val_records],
        "test": [r["rel_path"] for r in test_records],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    return train_records, val_records, test_records, "created"


class ExDarkDataset(Dataset):
    """PyTorch Dataset yielding resized `[0, 1]` RGB tensors and scaled `xyxy` targets."""

    def __init__(self, items: Sequence[Dict[str, Any]], image_size: int = 320):
        self.items = list(items)
        self.image_size = int(image_size)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        rec = self.items[idx]
        with Image.open(rec["image_path"]) as src:
            im = src.convert("RGB")
        orig_w, orig_h = im.size

        resized = im.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        image_tensor = TF.to_tensor(resized)

        boxes = torch.tensor(rec["boxes"], dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor(rec["labels"], dtype=torch.int64)

        boxes[:, [0, 2]] *= float(self.image_size) / float(orig_w)
        boxes[:, [1, 3]] *= float(self.image_size) / float(orig_h)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0.0, float(self.image_size))
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0.0, float(self.image_size))

        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes = boxes[valid]
        labels = labels[valid]

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx], dtype=torch.int64),
            "orig_size": torch.tensor([orig_h, orig_w], dtype=torch.int64),
            "area": (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]),
            "iscrowd": torch.zeros(len(boxes), dtype=torch.int64),
        }
        return image_tensor, target


def collate_fn(batch: Sequence[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]):
    images, targets = zip(*batch)
    return list(images), list(targets)


def build_dataloaders(
    train_records: Sequence[Dict[str, Any]],
    val_records: Sequence[Dict[str, Any]],
    test_records: Sequence[Dict[str, Any]],
    image_size: int = 320,
    batch_size: int = 4,
    num_workers: int = 2,
    pin_memory: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test DataLoaders."""
    # On Windows, num_workers > 0 inside interactive notebooks/tests can spawn slowly; keep configurable.
    train_ds = ExDarkDataset(train_records, image_size=image_size)
    val_ds = ExDarkDataset(val_records, image_size=image_size)
    test_ds = ExDarkDataset(test_records, image_size=image_size)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=(batch_size > 1 and len(train_ds) >= batch_size),
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader
