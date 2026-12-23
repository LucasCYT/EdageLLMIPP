"""YAML configuration loader with deep inheritance and GPU-adaptive precision routing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class GpuExecutionPlan:
    """Resolved runtime precision and baseline eligibility for the detected accelerator."""

    tier: str
    gpu_name: str
    vram_gb: float
    llm_precision: str
    allow_b2_full_mask_fp16: bool
    recommended_role: str


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_experiment_config(config_path: str | Path) -> dict[str, Any]:
    """Load an experiment YAML file, automatically merging `inherits` if specified."""
    path = Path(config_path).resolve()
    data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    parent_ref = data.pop("inherits", None)
    if parent_ref:
        parent_path = (path.parent / parent_ref).resolve()
        parent_cfg = load_experiment_config(parent_path)
        return _deep_merge(parent_cfg, data)
    return data


def resolve_gpu_profile(
    gpu_name: str | None,
    vram_gb: float | None,
    config: dict[str, Any],
) -> GpuExecutionPlan:
    """Map detected GPU hardware to Google AI Pro tier policy (T4 / L4 / A100 / fallback)."""
    profiles = config.get("gpu_profiles", {})
    name = (gpu_name or "CPU/Unknown").strip()
    upper = name.upper()
    vram = float(vram_gb or 0.0)

    if "A100" in upper or vram >= 38.0:
        spec = profiles.get("a100", {})
        return GpuExecutionPlan(
            tier="a100",
            gpu_name=name,
            vram_gb=vram,
            llm_precision=spec.get("llm_precision", "fp16"),
            allow_b2_full_mask_fp16=bool(spec.get("allow_b2_full_mask_fp16", True)),
            recommended_role="Final publication runs & Baseline 2 (Full-Model FP16 Mask)",
        )
    if "L4" in upper or vram >= 22.0:
        spec = profiles.get("l4", {})
        return GpuExecutionPlan(
            tier="l4",
            gpu_name=name,
            vram_gb=vram,
            llm_precision=spec.get("llm_precision", "fp16"),
            allow_b2_full_mask_fp16=bool(spec.get("allow_b2_full_mask_fp16", False)),
            recommended_role="Primary workhorse (Track 1 all + Track 2 FP16 Proposed & 4-bit ctrl)",
        )
    if "T4" in upper or vram >= 14.0:
        spec = profiles.get("t4", {})
        return GpuExecutionPlan(
            tier="t4",
            gpu_name=name,
            vram_gb=vram,
            llm_precision=spec.get("llm_precision", "4bit"),
            allow_b2_full_mask_fp16=bool(spec.get("allow_b2_full_mask_fp16", False)),
            recommended_role="Dev/smoke testing & 4-bit quantized LLM runs",
        )
    return GpuExecutionPlan(
        tier="cpu_or_mps",
        gpu_name=name,
        vram_gb=vram,
        llm_precision="fp32",
        allow_b2_full_mask_fp16=False,
        recommended_role="Unit tests, protocol validation, and local DESFire EV3 hardware bench",
    )
