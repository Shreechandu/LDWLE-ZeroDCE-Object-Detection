"""Standalone FastAPI entrypoint for the LDWLE web UI and REST API."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import uvicorn

from ldwle.api import create_app
from ldwle.config import LDWLEConfig


def _build_default_app():
    cfg_path = ROOT / "config.yaml"
    cfg = LDWLEConfig.from_yaml(cfg_path) if cfg_path.exists() else LDWLEConfig()
    return create_app(default_confidence=cfg.default_confidence)


app = _build_default_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the LDWLE FastAPI server + Web UI.")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to ldwle_best.pth")
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--confidence", type=float, default=None)
    args = parser.parse_args()

    cfg = LDWLEConfig.from_yaml(args.config) if args.config.exists() else LDWLEConfig()
    srv_app = create_app(
        checkpoint_path=args.checkpoint,
        default_confidence=args.confidence if args.confidence is not None else cfg.default_confidence,
    )
    uvicorn.run(
        srv_app,
        host=args.host or cfg.api_host,
        port=args.port if args.port is not None else cfg.api_port,
    )


if __name__ == "__main__":
    main()
