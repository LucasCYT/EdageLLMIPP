"""M1 acceptance tests: dual-track isolation boundary, configs, schemas, and core contracts."""

from __future__ import annotations

import csv
import subprocess
from pathlib import Path

import pytest

from core_framework import (
    BENCHMARK_CSV_COLUMNS,
    TRACE_CSV_COLUMNS,
    AuthenticationFailedError,
    AuthState,
    BaselineMode,
    BenchmarkRecord,
    CardAbsentError,
    DebitReceipt,
    HardwareTraceRecord,
    HardwareTraceSummary,
    InsufficientBalanceError,
    RollbackDetectedError,
    TraceOpType,
    append_benchmark_records,
    append_trace_records,
    load_experiment_config,
    resolve_gpu_profile,
    secure_zeroize,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_required_directory_skeleton_exists() -> None:
    expected = [
        "configs",
        "hardware_bench",
        "core_framework",
        "masking_baselines",
        "private_adapters",
        "experiments/track1_medimg",
        "experiments/track2_llm_lora",
        "results/raw",
        "results/figures",
        "paper_assets",
    ]
    for rel in expected:
        assert (REPO_ROOT / rel).is_dir(), f"Missing required directory: {rel}"


def test_git_confidentiality_boundary_ignores_private_adapters_and_secrets() -> None:
    ignored_probes = [
        "private_adapters/proprietary_mask.py",
        "private_adapters/fused_kernel.cu",
        "secrets/master.key",
        "demo.p12",
        "02_Antigravity專案交接藍圖.gdoc",
    ]
    for probe in ignored_probes:
        res = subprocess.run(
            ["git", "check-ignore", "-q", probe],
            cwd=REPO_ROOT,
            check=False,
        )
        assert res.returncode == 0, f"Confidential path is NOT ignored by git: {probe}"

    tracked = subprocess.run(
        ["git", "ls-files", "private_adapters"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert tracked.stdout.strip() == "", "private_adapters/ must never contain tracked files!"


def test_experiment_configs_inherit_and_resolve_gpu_tiers() -> None:
    base = load_experiment_config(REPO_ROOT / "configs" / "base.yaml")
    t1 = load_experiment_config(REPO_ROOT / "configs" / "track1_medimg.yaml")
    t2 = load_experiment_config(REPO_ROOT / "configs" / "track2_llm_lora.yaml")

    assert base["publication_style"]["single_column_width_in"] == 3.5
    assert base["publication_style"]["double_column_width_in"] == 7.16
    assert t1["track"] == "track1_medimg"
    assert t1["recovery_attack"]["enabled"] is True
    assert t2["track"] == "track2_llm_lora"
    assert t2["metering"]["mode"] == "batch"

    t4_plan = resolve_gpu_profile("Tesla T4", 15.0, t2)
    l4_plan = resolve_gpu_profile("NVIDIA L4", 24.0, t2)
    a100_plan = resolve_gpu_profile("NVIDIA A100-SXM4-40GB", 40.0, t2)

    assert t4_plan.tier == "t4" and t4_plan.llm_precision == "4bit"
    assert l4_plan.tier == "l4" and l4_plan.llm_precision == "fp16"
    assert l4_plan.allow_b2_full_mask_fp16 is False
    assert a100_plan.tier == "a100" and a100_plan.allow_b2_full_mask_fp16 is True


def test_fail_closed_exceptions_and_memory_zeroization() -> None:
    assert CardAbsentError().auth_state == AuthState.NO_CARD
    assert AuthenticationFailedError().auth_state == AuthState.WRONG_KEY
    assert InsufficientBalanceError().auth_state == AuthState.ZERO_TOKEN
    assert RollbackDetectedError().auth_state == AuthState.ROLLBACK_ATTEMPT

    secret = bytearray(b"super_secret_32byte_card_key_123")
    receipt = DebitReceipt(
        unlock_secret=secret,
        tmc_counter=42,
        tmv=b"\xaa" * 8,
        remaining_balance=999,
        batch_size=1,
        latency_ms=14.2,
    )
    receipt.zeroize()
    assert receipt.unlock_secret == bytearray(len(secret))

    extra = bytearray(b"\xff\xee\xdd")
    secure_zeroize(extra)
    assert extra == bytearray(b"\x00\x00\x00")


def test_trace_and_benchmark_csv_schemas(tmp_path: Path) -> None:
    trace_csv = tmp_path / "trace.csv"
    append_trace_records(
        trace_csv,
        [
            HardwareTraceRecord(
                tx_id=1,
                op_type=TraceOpType.FULL_CYCLE.value,
                latency_ms=18.5,
                tmc_counter=101,
                remaining_balance=999,
                status="ok",
            )
        ],
    )
    with trace_csv.open(encoding="utf-8") as f:
        header = next(csv.reader(f))
    assert tuple(header) == TRACE_CSV_COLUMNS

    summary_path = tmp_path / "summary.json"
    summary = HardwareTraceSummary(
        op_type="full_cycle",
        sample_count=1000,
        mean=18.2,
        std=1.4,
        p50=18.0,
        p95=20.5,
        p99=22.1,
    )
    summary.to_json(summary_path)
    assert HardwareTraceSummary.from_json(summary_path) == summary

    bench_csv = tmp_path / "bench.csv"
    rec = BenchmarkRecord(
        track="track1_medimg",
        model="resnet50",
        dataset="pneumoniamnist",
        masking_algo="xor",
        layer_selection="sensitivity_cross_layer",
        baseline_mode=BaselineMode.PROPOSED.value,
        protect_ratio=3.0,
        batch_size=1,
        auth_state=AuthState.VALID.value,
        cold_start_s=1.25,
        latency_ms=22.4,
        ttft_ms=None,
        tpot_ms=None,
        throughput=44.6,
        vram_overhead_mb=18.0,
        utility_metric=0.962,
        recovery_ft_budget_pct=None,
    )
    append_benchmark_records(bench_csv, [rec])
    with bench_csv.open(encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert tuple(rows[0]) == BENCHMARK_CSV_COLUMNS
    assert len(rows) == 2

    with pytest.raises(ValueError):
        BenchmarkRecord(
            track="invalid_track",
            model="resnet50",
            dataset="pneumoniamnist",
            masking_algo="xor",
            layer_selection="head_only",
            baseline_mode=BaselineMode.PROPOSED.value,
            protect_ratio=1.0,
            batch_size=1,
            auth_state="valid",
            cold_start_s=1.0,
            latency_ms=10.0,
            ttft_ms=None,
            tpot_ms=None,
            throughput=100.0,
            vram_overhead_mb=10.0,
            utility_metric=0.9,
        ).validate()
