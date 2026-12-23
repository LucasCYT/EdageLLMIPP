"""Colab & local preflight check for GPU tier routing, dependencies, and isolation rules."""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from core_framework.config_loader import load_experiment_config, resolve_gpu_profile

REPO_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_DIRS = (
    "configs",
    "hardware_bench",
    "core_framework",
    "masking_baselines",
    "private_adapters",
    "experiments",
    "results",
    "paper_assets",
)
OPTIONAL_MODULES = (
    "yaml",
    "numpy",
    "torch",
    "timm",
    "medmnist",
    "transformers",
    "peft",
    "bitsandbytes",
    "smartcard",
    "cryptography",
    "matplotlib",
    "pandas",
)


def detect_accelerator() -> tuple[str, float]:
    """Detect CUDA GPU (name, VRAM GB), Apple MPS, or CPU without hard-requiring torch."""
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = round(props.total_memory / (1024**3), 2)
            return props.name, vram_gb
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "Apple Silicon MPS", 0.0
    except (ImportError, RuntimeError, OSError):
        return f"CPU ({platform.machine()})", 0.0
    return f"CPU ({platform.machine()})", 0.0


def check_modules() -> dict[str, bool]:
    status: dict[str, bool] = {}
    for mod in OPTIONAL_MODULES:
        try:
            importlib.import_module(mod)
            status[mod] = True
        except (ImportError, OSError):
            status[mod] = False
    return status


def run_preflight(config_path: Path) -> dict[str, Any]:
    cfg = load_experiment_config(config_path)
    gpu_name, vram_gb = detect_accelerator()
    gpu_plan = resolve_gpu_profile(gpu_name, vram_gb, cfg)
    missing_dirs = [d for d in REQUIRED_DIRS if not (REPO_ROOT / d).is_dir()]

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "in_colab": "google.colab" in sys.modules or Path("/content").is_dir(),
        "config_loaded": str(config_path),
        "target_venue": cfg.get("project", {}).get("target_venue"),
        "gpu_plan": asdict(gpu_plan),
        "missing_directories": missing_dirs,
        "installed_modules": check_modules(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Preflight environment check (Local / Colab).")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "base.yaml",
        help="Path to YAML config file.",
    )
    args = parser.parse_args()
    report = run_preflight(args.config)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if report["missing_directories"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
