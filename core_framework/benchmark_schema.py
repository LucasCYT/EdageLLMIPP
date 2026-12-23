"""Standardized CSV/JSON schemas for hardware traces (§4.3) and benchmark results (§4.5)."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path


class BaselineMode(str, Enum):
    """Canonical baseline and proposed modes across both experimental tracks."""

    B0_NATIVE = "B0_Native"
    B1_DISK_AES = "B1_DiskAES"
    B2_FULL_MASK = "B2_FullMask"
    PROPOSED = "Proposed"


class TraceOpType(str, Enum):
    """Physical DESFire EV3 operation categories logged during 1,000-tx hardware bench."""

    AUTH_EV2 = "auth_ev2"
    READ_SECRET = "read_secret"
    DEBIT_COMMIT = "debit_commit"
    FULL_CYCLE = "full_cycle"


TRACE_CSV_COLUMNS: tuple[str, ...] = (
    "tx_id",
    "op_type",
    "latency_ms",
    "tmc_counter",
    "remaining_balance",
    "status",
)

BENCHMARK_CSV_COLUMNS: tuple[str, ...] = (
    "track",
    "model",
    "dataset",
    "masking_algo",
    "layer_selection",
    "baseline_mode",
    "protect_ratio",
    "batch_size",
    "auth_state",
    "cold_start_s",
    "latency_ms",
    "ttft_ms",
    "tpot_ms",
    "throughput",
    "vram_overhead_mb",
    "utility_metric",
    "recovery_ft_budget_pct",
)

VALID_AUTH_STATES = frozenset(
    {"valid", "no_card", "wrong_key", "zero_token", "rollback_attempt", "comm_error"}
)
VALID_MASKING_ALGOS = frozenset({"none", "xor", "perm_sign"})
VALID_LAYER_SELECTIONS = frozenset({"none", "head_only", "sensitivity_cross_layer", "full_model"})
VALID_BASELINE_MODES = frozenset(m.value for m in BaselineMode)


@dataclass(frozen=True)
class HardwareTraceRecord:
    """Single hardware transaction latency & audit log entry (§4.3)."""

    tx_id: int
    op_type: str
    latency_ms: float
    tmc_counter: int
    remaining_balance: int
    status: str

    def validate(self) -> None:
        if self.tx_id < 0:
            raise ValueError(f"tx_id must be >= 0, got {self.tx_id}")
        if self.op_type not in {op.value for op in TraceOpType}:
            raise ValueError(f"Invalid op_type: {self.op_type}")
        if self.latency_ms < 0:
            raise ValueError(f"latency_ms must be >= 0, got {self.latency_ms}")
        if self.tmc_counter < 0 or self.remaining_balance < 0:
            raise ValueError("tmc_counter and remaining_balance must be non-negative")


@dataclass(frozen=True)
class HardwareTraceSummary:
    """Distribution statistics loaded by TraceDrivenEV3Simulator (§4.3)."""

    op_type: str
    sample_count: int
    mean: float
    std: float
    p50: float
    p95: float
    p99: float
    source_hardware: str = "NXP_MIFARE_DESFire_EV3"

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> HardwareTraceSummary:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(**data)


@dataclass(frozen=True)
class BenchmarkRecord:
    """Unified experiment output record consumed by M6 IEEE JBHI plotting scripts (§4.5)."""

    track: str
    model: str
    dataset: str
    masking_algo: str
    layer_selection: str
    baseline_mode: str
    protect_ratio: float
    batch_size: int
    auth_state: str
    cold_start_s: float
    latency_ms: float | None
    ttft_ms: float | None
    tpot_ms: float | None
    throughput: float
    vram_overhead_mb: float
    utility_metric: float
    recovery_ft_budget_pct: float | None = None

    def validate(self) -> None:
        if self.track not in {"track1_medimg", "track2_llm_lora"}:
            raise ValueError(f"Invalid track: {self.track}")
        if self.masking_algo not in VALID_MASKING_ALGOS:
            raise ValueError(f"Invalid masking_algo: {self.masking_algo}")
        if self.layer_selection not in VALID_LAYER_SELECTIONS:
            raise ValueError(f"Invalid layer_selection: {self.layer_selection}")
        if self.baseline_mode not in VALID_BASELINE_MODES:
            raise ValueError(f"Invalid baseline_mode: {self.baseline_mode}")
        if not (0.0 <= self.protect_ratio <= 100.0):
            raise ValueError(f"protect_ratio must be in [0, 100], got {self.protect_ratio}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.auth_state not in VALID_AUTH_STATES:
            raise ValueError(f"Invalid auth_state: {self.auth_state}")
        if self.recovery_ft_budget_pct is not None and not (
            0.0 <= self.recovery_ft_budget_pct <= 100.0
        ):
            raise ValueError(
                f"recovery_ft_budget_pct must be in [0, 100], got {self.recovery_ft_budget_pct}"
            )

    def to_csv_row(self) -> dict[str, str]:
        self.validate()
        raw = asdict(self)
        return {
            col: "" if raw[col] is None else str(raw[col]) for col in BENCHMARK_CSV_COLUMNS
        }


def append_trace_records(csv_path: Path, records: Iterable[HardwareTraceRecord]) -> None:
    """Validate and append hardware trace records to CSV with canonical header."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(TRACE_CSV_COLUMNS))
        if write_header:
            writer.writeheader()
        for rec in records:
            rec.validate()
            writer.writerow(asdict(rec))


def append_benchmark_records(csv_path: Path, records: Iterable[BenchmarkRecord]) -> None:
    """Validate and append benchmark records to CSV with canonical header."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(BENCHMARK_CSV_COLUMNS))
        if write_header:
            writer.writeheader()
        for rec in records:
            writer.writerow(rec.to_csv_row())
