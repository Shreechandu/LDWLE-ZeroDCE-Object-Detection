"""Comprehensive automated verification suite for LDWLE."""

from __future__ import annotations

import io
import json
import py_compile
import sys
from pathlib import Path

import nbformat
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ldwle.api import create_app
from ldwle.config import LDWLEConfig, validate_dataset_paths
from ldwle.dataset import (
    CLASS_TO_ID,
    EXDARK_CLASSES,
    ID_TO_CLASS,
    build_dataloaders,
    create_or_load_split_manifest,
    load_exdark_records,
    parse_bbgt_file,
)
from ldwle.engine import load_model_from_checkpoint, run_training_pipeline
from ldwle.losses import enhancement_loss_components
from ldwle.metrics import evaluate_detector
from ldwle.model import LDWLE, ZeroDCE


def _create_synthetic_exdark(base_dir: Path, num_per_class: int = 4):
    """Build a realistic synthetic ExDark image + BBGT annotation tree (with __MACOSX noise)."""
    img_root = base_dir / "ExDark"
    ann_root = base_dir / "ExDark_Anno"
    classes = ["Bicycle", "Car", "People"]
    for cname in classes:
        (img_root / cname).mkdir(parents=True, exist_ok=True)
        (ann_root / cname).mkdir(parents=True, exist_ok=True)
        for i in range(num_per_class):
            fname = f"2026_{cname}_{i:02d}.jpg"
            im = Image.new("RGB", (160, 120), color=(20 + i * 5, 25 + i * 3, 30))
            im.save(img_root / cname / fname, format="JPEG")
            # Include comment, valid box, out-of-bounds box (clipped), invalid zero-w box, and unknown class
            ann_lines = [
                "% bbGt version=3",
                f"{cname} 10 15 60 50 0 0 0 0 0",
                f"{cname} 130 90 50 50 0 0 0 0 0",
                f"{cname} 50 50 0 20 0 0 0 0 0",
                "Spaceship 10 10 20 20 0 0 0 0 0",
            ]
            (ann_root / cname / f"{fname}.txt").write_text("\n".join(ann_lines), encoding="utf-8")

    # Add macOS AppleDouble noise that should be ignored
    (img_root / "__MACOSX" / "Bicycle").mkdir(parents=True, exist_ok=True)
    (img_root / "__MACOSX" / "Bicycle" / "._fake.jpg").write_bytes(b"not an image")
    (ann_root / "__MACOSX" / "Bicycle").mkdir(parents=True, exist_ok=True)
    (ann_root / "__MACOSX" / "Bicycle" / "._2026_Bicycle_00.jpg.txt").write_text("Bicycle 1 1 10 10")
    return img_root, ann_root


def test_python_syntax_and_notebook_cells():
    py_files = [
        PROJECT_ROOT / "train.py",
        PROJECT_ROOT / "evaluate.py",
        PROJECT_ROOT / "infer.py",
        PROJECT_ROOT / "run_experiments.py",
        PROJECT_ROOT / "app.py",
        *(PROJECT_ROOT / "src" / "ldwle").glob("*.py"),
    ]
    for pf in py_files:
        py_compile.compile(str(pf), doraise=True)

    nb = nbformat.read(PROJECT_ROOT / "ldwlef.ipynb", as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 10
    for idx, cell in enumerate(code_cells):
        src_lines = [ln for ln in cell.source.splitlines() if not ln.lstrip().startswith(("!", "%"))]
        compile("\n".join(src_lines), f"ldwlef.ipynb#cell_{idx}", "exec")


def test_class_mapping_background_zero():
    assert len(EXDARK_CLASSES) == 12
    assert CLASS_TO_ID["bicycle"] == 1
    assert CLASS_TO_ID["table"] == 12
    assert 0 not in ID_TO_CLASS


def test_missing_dataset_raises_actionable_error(tmp_path: Path):
    with pytest.raises(FileNotFoundError) as exc_info:
        validate_dataset_paths(tmp_path / "missing_img", tmp_path / "missing_ann")
    assert "ExDark" in str(exc_info.value)


def test_bbgt_parsing_clipping_and_dataset_loader(tmp_path: Path):
    img_root, ann_root = _create_synthetic_exdark(tmp_path, num_per_class=4)
    records, report = load_exdark_records(img_root, ann_root, verify_images=True)

    assert report.images_indexed == 12
    assert report.annotation_files == 12
    assert report.valid_image_annotation_pairs == 12
    assert report.invalid_box_lines == 12  # 1 zero-width box per file
    assert report.unknown_classes == {"Spaceship": 12}
    assert report.valid_boxes == 24  # 2 valid boxes per file (one clipped to 160x120)

    # Check clipping on second box [130, 90, 180, 140] -> [130, 90, 160, 120]
    assert records[0]["boxes"][1] == [130.0, 90.0, 160.0, 120.0]

    # Check portable manifest creation and cross-root reuse
    manifest_path = tmp_path / "split_manifest.json"
    tr1, va1, te1, st1 = create_or_load_split_manifest(records, manifest_path, seed=42)
    assert st1 == "created"
    assert len(tr1) + len(va1) + len(te1) == 12
    tr2, va2, te2, st2 = create_or_load_split_manifest(records, manifest_path, seed=42)
    assert st2 == "reused"
    assert [r["rel_path"] for r in tr1] == [r["rel_path"] for r in tr2]


def test_model_forward_losses_and_gradient_flow():
    torch.manual_seed(0)
    enhancer = ZeroDCE()
    x = torch.rand(2, 3, 64, 64) * 0.25
    enh, curves = enhancer(x)
    assert enh.shape == (2, 3, 64, 64)
    assert curves.shape == (2, 24, 64, 64)
    assert float(enh.detach().min()) >= 0.0 and float(enh.detach().max()) <= 1.0

    loss_val, comps = enhancement_loss_components(x, enh, curves)
    assert torch.isfinite(loss_val)
    assert set(comps.keys()) == {"spatial_loss", "exposure_loss", "color_loss", "smooth_loss"}

    # Verify LDWLE supports 480x480 without downsampling back to 320x320 (batch>=2 for BatchNorm)
    m480 = LDWLE(num_classes=13, pretrained=False, image_size=480)
    assert m480.detector.transform.fixed_size == (480, 480)
    # Verify pretrained=True and pretrained=False share identical channel architecture
    m_pre = LDWLE(num_classes=13, pretrained=True, image_size=320)
    m_nopre = LDWLE(num_classes=13, pretrained=False, image_size=320)
    m_nopre.load_state_dict(m_pre.state_dict())
    m480.train()
    imgs = [torch.rand(3, 480, 480) * 0.2, torch.rand(3, 480, 480) * 0.2]
    targs = [
        {"boxes": torch.tensor([[50.0, 50.0, 200.0, 200.0]]), "labels": torch.tensor([1], dtype=torch.int64)},
        {"boxes": torch.tensor([[30.0, 40.0, 180.0, 220.0]]), "labels": torch.tensor([2], dtype=torch.int64)},
    ]
    det_losses, enh_list, curves_list = m480(imgs, targs)
    assert curves_list is not None and enh_list[0].shape == (3, 480, 480)
    det_only = sum(det_losses.values())
    det_only.backward()
    enh_grad = sum(float(p.grad.abs().sum()) for p in m480.enhancer.parameters() if p.grad is not None)
    assert enh_grad > 0.0


def test_training_resume_eval_fallback_and_api(tmp_path: Path):
    img_root, ann_root = _create_synthetic_exdark(tmp_path, num_per_class=4)
    cfg = LDWLEConfig(
        image_root=str(img_root),
        annotation_root=str(ann_root),
        output_dir=str(tmp_path / "outputs"),
        experiment_name="unit_smoke",
        epochs=1,
        batch_size=2,
        num_workers=0,
        pretrained_detector=False,
        run_mode="train_fresh",
        score_threshold=0.05,
    )
    records, _ = load_exdark_records(img_root, ann_root)
    tr, va, te, _ = create_or_load_split_manifest(records, cfg.manifest_path, seed=cfg.seed)
    tr_l, va_l, te_l = build_dataloaders(tr, va, te, image_size=cfg.image_size, batch_size=cfg.batch_size, num_workers=0)

    res1 = run_training_pipeline(cfg, tr_l, va_l, te_l, max_train_batches=2, max_val_batches=1)
    assert Path(res1["best_checkpoint"]).exists()
    assert cfg.latest_checkpoint_path.exists()
    assert (cfg.experiment_dir / "test_metrics.json").exists()
    assert (cfg.experiment_dir / "per_class_metrics.csv").exists()
    assert (cfg.experiment_dir / "raw_vs_enhanced_test.json").exists()

    # Resume to epoch 2
    cfg.run_mode = "resume"
    cfg.epochs = 2
    res2 = run_training_pipeline(cfg, tr_l, va_l, te_l, max_train_batches=2, max_val_batches=1)
    assert len(res2["history"]) == 2

    # Evaluate mode + fallback evaluation check
    loaded_model, _ = load_model_from_checkpoint(cfg.best_checkpoint_path, torch.device("cpu"))
    fb_metrics = evaluate_detector(loaded_model, te_l, torch.device("cpu"), score_threshold=0.05, use_torchmetrics=False)
    assert "fallback_map_50" in fb_metrics

    # FastAPI with missing checkpoint -> 503
    app_missing = create_app(checkpoint_path=tmp_path / "does_not_exist.pth")
    c_missing = TestClient(app_missing)
    assert c_missing.get("/health").json()["model_loaded"] is False
    img_bytes = io.BytesIO()
    Image.new("RGB", (64, 64), color=(15, 20, 25)).save(img_bytes, format="JPEG")
    assert c_missing.post("/detect", files={"file": ("t.jpg", img_bytes.getvalue(), "image/jpeg")}).status_code == 503

    # FastAPI with loaded best checkpoint
    app_ok = create_app(checkpoint_path=cfg.best_checkpoint_path)
    c_ok = TestClient(app_ok)
    assert c_ok.get("/").status_code == 200
    assert c_ok.get("/health").json()["model_loaded"] is True
    assert c_ok.post("/detect", files={"file": ("t.jpg", img_bytes.getvalue(), "image/jpeg")}).status_code == 200
    assert c_ok.post("/enhance", files={"file": ("t.jpg", img_bytes.getvalue(), "image/jpeg")}).status_code == 200
    r_ana = c_ok.post("/analyze", files={"file": ("t.jpg", img_bytes.getvalue(), "image/jpeg")})
    assert r_ana.status_code == 200
    assert "enhanced_image_data_uri" in r_ana.json()
    # Invalid upload -> 400
    assert c_ok.post("/detect", files={"file": ("bad.txt", b"hello", "text/plain")}).status_code == 400
    assert c_ok.post("/detect", files={"file": ("bad.jpg", b"not_jpeg", "image/jpeg")}).status_code == 400


def test_cli_evaluate_infer_and_experiments(tmp_path: Path):
    import subprocess

    img_root, ann_root = _create_synthetic_exdark(tmp_path, num_per_class=4)
    out_dir = tmp_path / "cli_out"
    py_exe = sys.executable

    # Run run_experiments.py across exp_a_baseline, exp_b_lr_5e5, and skipped 480 on CPU
    cmd_exp = [
        py_exe,
        str(PROJECT_ROOT / "run_experiments.py"),
        "--experiments",
        "exp_a_baseline",
        "exp_b_lr_5e5",
        "exp_d_size_480",
        "--image-root",
        str(img_root),
        "--annotation-root",
        str(ann_root),
        "--output-dir",
        str(out_dir),
        "--max-train-batches",
        "2",
        "--max-val-batches",
        "1",
        "--skip-480-on-cpu",
    ]
    # Override epochs=1 cleanly via temp config so test runs quickly
    cfg_copy = (PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8").replace("epochs: 10", "epochs: 1").replace("num_workers: 2", "num_workers: 0").replace("batch_size: 4", "batch_size: 2")
    tmp_cfg = tmp_path / "cfg.yaml"
    tmp_cfg.write_text(cfg_copy, encoding="utf-8")
    cmd_exp.extend(["--config", str(tmp_cfg)])

    res_exp = subprocess.run(cmd_exp, cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=False)
    assert res_exp.returncode == 0, res_exp.stderr
    assert (out_dir / "experiment_comparison.csv").exists()
    assert (out_dir / "experiment_comparison.json").exists()
    comp = json.loads((out_dir / "experiment_comparison.json").read_text(encoding="utf-8"))
    assert len(comp) == 3
    assert comp[0]["status"] == "completed"
    assert comp[2]["status"].startswith("not_run")

    best_ckpt = out_dir / "experiments" / "exp_a_baseline" / "checkpoints" / "ldwle_best.pth"
    assert best_ckpt.exists()

    # Run evaluate.py CLI
    cmd_eval = [
        py_exe,
        str(PROJECT_ROOT / "evaluate.py"),
        "--config",
        str(tmp_cfg),
        "--checkpoint",
        str(best_ckpt),
        "--image-root",
        str(img_root),
        "--annotation-root",
        str(ann_root),
        "--output-dir",
        str(out_dir),
        "--score-threshold",
        "0.05",
        "--compare-raw",
    ]
    res_eval = subprocess.run(cmd_eval, cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=False)
    assert res_eval.returncode == 0, res_eval.stderr
    assert (out_dir / "evaluation" / "test_metrics.json").exists()
    assert (out_dir / "evaluation" / "raw_vs_enhanced.json").exists()

    # Run infer.py CLI
    cmd_inf = [
        py_exe,
        str(PROJECT_ROOT / "infer.py"),
        "--config",
        str(tmp_cfg),
        "--checkpoint",
        str(best_ckpt),
        "--image-root",
        str(img_root),
        "--annotation-root",
        str(ann_root),
        "--output-dir",
        str(out_dir / "infer"),
        "--confidence",
        "0.05",
        "--num-test-samples",
        "2",
    ]
    res_inf = subprocess.run(cmd_inf, cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=False)
    assert res_inf.returncode == 0, res_inf.stderr
    assert (out_dir / "infer" / "comparison_panel.png").exists()
    assert (out_dir / "infer" / "predictions.json").exists()
