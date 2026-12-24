"""M4 verification tests: Track 1 config, notebook integrity, resume keys, and metrics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from core_framework import (
    AuthState,
    BaselineMode,
    BenchmarkRecord,
    HeadOnlySelector,
    append_benchmark_records,
    load_experiment_config,
)
from experiments.track1_medimg.run_track1 import _has_key, _load_completed_keys

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_head_only_selector_skips_1d_batchnorm_weights() -> None:
    rng = np.random.default_rng(0)
    mock_resnet = {
        "layer4.2.conv3.weight": rng.normal(0, 0.1, size=(64, 32, 1, 1)).astype(np.float32),
        "layer4.2.bn3.weight": np.ones((64,), dtype=np.float32),
        "layer4.2.bn3.bias": np.zeros((64,), dtype=np.float32),
        "fc.weight": rng.normal(0, 0.1, size=(2, 64)).astype(np.float32),
        "fc.bias": np.zeros((2,), dtype=np.float32),
    }
    specs = HeadOnlySelector().select_parameters(mock_resnet.items(), protect_ratio=5.0)
    names = {s.param_name for s in specs}
    assert "fc.weight" in names
    assert "layer4.2.bn3.weight" not in names
    assert all(len(s.shape) >= 2 for s in specs)


def test_track1_config_locks_brain_tumor_mri() -> None:
    cfg = load_experiment_config(REPO_ROOT / "configs" / "track1_medimg.yaml")
    hr = cfg["datasets"]["high_res_clinical"]
    assert hr["active_dataset"] == "brain_tumor_mri"
    assert hr["num_classes"] == 4
    assert len(hr["hf_mirrors"]) >= 2
    assert cfg["recovery_attack"]["enabled"] is True
    assert cfg["recovery_attack"]["ft_budget_pcts"] == [1.0, 5.0, 10.0]


def test_track1_colab_notebook_is_valid_l4_ipynb() -> None:
    nb_path = REPO_ROOT / "experiments" / "track1_medimg" / "Track1_MedImg_Colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["metadata"]["colab"]["gpuType"] == "L4"
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 5
    joined = "\n".join("".join(c["source"]) for c in code_cells)
    assert "brain_tumor_mri" in joined
    assert "run_track1.py" in joined
    assert "colab_preflight.py" in joined


def test_track1_resume_key_deduplication(tmp_path: Path) -> None:
    csv_path = tmp_path / "track1_resume.csv"
    rec = BenchmarkRecord(
        track="track1_medimg",
        model="resnet50",
        dataset="brain_tumor_mri",
        masking_algo="xor",
        layer_selection="sensitivity_cross_layer",
        baseline_mode=BaselineMode.PROPOSED.value,
        protect_ratio=3.0,
        batch_size=1,
        auth_state=AuthState.VALID.value,
        cold_start_s=1.1,
        latency_ms=21.5,
        ttft_ms=None,
        tpot_ms=None,
        throughput=46.5,
        vram_overhead_mb=12.0,
        utility_metric=0.975,
        recovery_ft_budget_pct=None,
    )
    append_benchmark_records(csv_path, [rec])
    completed = _load_completed_keys(csv_path)

    assert _has_key(
        completed,
        "resnet50",
        "brain_tumor_mri",
        "xor",
        "sensitivity_cross_layer",
        "Proposed",
        3.0,
        1,
        None,
    )
    assert not _has_key(
        completed,
        "vit_base",
        "brain_tumor_mri",
        "xor",
        "sensitivity_cross_layer",
        "Proposed",
        3.0,
        1,
        None,
    )
