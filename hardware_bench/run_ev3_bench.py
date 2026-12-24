"""Physical 1,000-tx NXP DESFire EV3 micro-benchmark & live VM Snapshot Rollback validation (M2).

Outputs:
- `hardware_bench/traces/ev3_1000tx_raw.csv` (per-op & full-cycle latency trace, §4.3 schema)
- `hardware_bench/traces/ev3_1000tx_summary.json` (mean, std, p50, p95, p99 for Colab simulator)
- `hardware_bench/traces/ev3_vm_rollback_report.json` (100% live rollback blocking proof)
"""

from __future__ import annotations

import argparse
import json
import secrets
import time
from pathlib import Path

import numpy as np

from core_framework import (
    DualModeTokenFSM,
    HardwareTraceRecord,
    HardwareTraceSummary,
    MeteringMode,
    RollbackDetectedError,
    TraceOpType,
    append_trace_records,
    wrap_mask_key,
)
from hardware_bench.desfire_ev3 import (
    ACADEMIC_RESEARCH_AID,
    DEFAULT_LAB_METER_KEY,
    DEFAULT_LAB_SECRET_KEY,
    SECRET_FILE_NO,
    VALUE_FILE_NO,
    DESFireEV3Anchor,
    DESFireEV3Client,
    PcscCardLink,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def run_physical_ev3_benchmark(
    *,
    num_transactions: int = 1000,
    output_raw_csv: Path = REPO_ROOT / "hardware_bench" / "traces" / "ev3_1000tx_raw.csv",
    output_summary_json: Path = REPO_ROOT / "hardware_bench" / "traces" / "ev3_1000tx_summary.json",
    reader_filter: str | None = None,
) -> HardwareTraceSummary:
    """Execute N real EV2 auth + secret read + irreversible debit + commit (TMC/TMV) cycles."""
    if output_raw_csv.exists():
        output_raw_csv.unlink()

    link = PcscCardLink(reader_filter=reader_filter)
    client = DESFireEV3Client(link)
    records: list[HardwareTraceRecord] = []
    full_latencies: list[float] = []
    auth_latencies: list[float] = []
    secret_latencies: list[float] = []
    debit_latencies: list[float] = []

    try:
        uid = link.get_uid()
        print(
            f"[M2 Bench] Reader='{link.reader_name}' | UID={uid.hex()} | "
            f"Running {num_transactions} physical EV3 cycles..."
        )
        t_all0 = time.perf_counter()

        for tx_id in range(1, num_transactions + 1):
            t_cycle0 = time.perf_counter()

            # 1. Reset auth state + EV2 AES-128 mutual auth (Key 1)
            t_a0 = time.perf_counter()
            client.select_application(ACADEMIC_RESEARCH_AID)
            client.authenticate_ev2_first(1, DEFAULT_LAB_SECRET_KEY)
            auth1_ms = (time.perf_counter() - t_a0) * 1000.0

            # 2. Key-gated 32-byte Unlock Secret read (FULL encrypted channel)
            t_r0 = time.perf_counter()
            _secret = client.read_data_full(SECRET_FILE_NO, 0, 32)
            read_ms = (time.perf_counter() - t_r0) * 1000.0

            # 3. EV2 mutual auth (Key 2) + Irreversible Value File Debit(1) + CommitTransaction(0x01)
            t_d0 = time.perf_counter()
            client.authenticate_ev2_first(2, DEFAULT_LAB_METER_KEY)
            client.debit_full(VALUE_FILE_NO, 1)
            commit = client.commit_transaction(return_tmac=True)
            remaining = client.get_value_full(VALUE_FILE_NO)
            debit_ms = (time.perf_counter() - t_d0) * 1000.0

            full_ms = (time.perf_counter() - t_cycle0) * 1000.0
            tmc = commit.tmc if commit.tmc is not None else tx_id

            auth_latencies.append(auth1_ms)
            secret_latencies.append(read_ms)
            debit_latencies.append(debit_ms)
            full_latencies.append(full_ms)

            records.extend(
                [
                    HardwareTraceRecord(
                        tx_id=tx_id,
                        op_type=TraceOpType.AUTH_EV2.value,
                        latency_ms=round(auth1_ms, 4),
                        tmc_counter=tmc,
                        remaining_balance=remaining,
                        status="ok",
                    ),
                    HardwareTraceRecord(
                        tx_id=tx_id,
                        op_type=TraceOpType.READ_SECRET.value,
                        latency_ms=round(read_ms, 4),
                        tmc_counter=tmc,
                        remaining_balance=remaining,
                        status="ok",
                    ),
                    HardwareTraceRecord(
                        tx_id=tx_id,
                        op_type=TraceOpType.DEBIT_COMMIT.value,
                        latency_ms=round(debit_ms, 4),
                        tmc_counter=tmc,
                        remaining_balance=remaining,
                        status="ok",
                    ),
                    HardwareTraceRecord(
                        tx_id=tx_id,
                        op_type=TraceOpType.FULL_CYCLE.value,
                        latency_ms=round(full_ms, 4),
                        tmc_counter=tmc,
                        remaining_balance=remaining,
                        status="ok",
                    ),
                ]
            )

            if tx_id % 100 == 0 or tx_id == num_transactions:
                elapsed = time.perf_counter() - t_all0
                print(
                    f"  [{tx_id:4d}/{num_transactions}] full={full_ms:.2f}ms "
                    f"(auth={auth1_ms:.1f}, read={read_ms:.1f}, debit+tmac={debit_ms:.1f}) | "
                    f"TMC={tmc} | bal={remaining} | elapsed={elapsed:.1f}s"
                )

        append_trace_records(output_raw_csv, records)

        arr = np.asarray(full_latencies, dtype=np.float64)
        p50, p95, p99 = np.percentile(arr, [50, 95, 99])
        summary = HardwareTraceSummary(
            op_type=TraceOpType.FULL_CYCLE.value,
            sample_count=len(full_latencies),
            mean=round(float(np.mean(arr)), 4),
            std=round(float(np.std(arr, ddof=1)), 4),
            p50=round(float(p50), 4),
            p95=round(float(p95), 4),
            p99=round(float(p99), 4),
            source_hardware=f"NXP_MIFARE_DESFire_EV3_8K_via_{link.reader_name.replace(' ', '_')}",
        )
        summary.to_json(output_summary_json)
        print(
            f"\n[M2 Bench] Saved raw trace ({len(records)} rows) -> {output_raw_csv}\n"
            f"[M2 Bench] Full-cycle stats (ms): mean={summary.mean:.2f}, std={summary.std:.2f}, "
            f"p50={summary.p50:.2f}, p95={summary.p95:.2f}, p99={summary.p99:.2f}"
        )
        return summary
    finally:
        link.close()


def run_live_vm_rollback_verification(
    *,
    trials: int = 10,
    output_report_json: Path = REPO_ROOT / "hardware_bench" / "traces" / "ev3_vm_rollback_report.json",
    reader_filter: str | None = None,
) -> dict[str, object]:
    """Run N live VM snapshot rollback attack trials against the physical DESFire EV3 chip."""
    anchor = DESFireEV3Anchor(reader_filter=reader_filter, use_hardware_tmac=True)
    blocked = 0
    trial_logs: list[dict[str, object]] = []

    try:
        # Read card unlock secret once to wrap a test K_mask envelope
        anchor.reset_auth_state()
        anchor.authenticate_ev2()
        init_rec = anchor.debit_and_fetch_secret(1, secrets.token_bytes(16))
        envelope = wrap_mask_key(
            secrets.token_bytes(32),
            init_rec.unlock_secret,
            model_id="m2-physical-ev3-rollback-test",
            algorithm="xor",
            protect_ratio=3.0,
            layer_selection="sensitivity_cross_layer",
        )
        init_rec.zeroize()

        fsm = DualModeTokenFSM(anchor, envelope, mode=MeteringMode.STRICT, batch_size=1)

        for trial in range(1, trials + 1):
            # Step 1: Legitimate committed inference -> capture VM snapshot
            with fsm.authorize_inference() as (_, tok_before):
                tmc_snap = tok_before.batch_tmc
            vm_snapshot = fsm.export_host_snapshot()

            # Step 2: Advance real hardware TMC & debit real Value File
            with fsm.authorize_inference() as (_, tok_adv):
                tmc_after = tok_adv.batch_tmc

            # Step 3: Roll back host VM memory/disk to vm_snapshot while physical EV3 stays advanced
            fsm.restore_host_snapshot(vm_snapshot)
            try:
                fsm.acquire_inference_key()
                was_blocked = False
                reason = "UNBLOCKED"
            except RollbackDetectedError as exc:
                was_blocked = True
                blocked += 1
                reason = str(exc)

            # Re-sync fresh FSM for next independent trial
            fsm = DualModeTokenFSM(anchor, envelope, mode=MeteringMode.STRICT, batch_size=1)
            trial_logs.append(
                {
                    "trial": trial,
                    "snapshot_tmc": tmc_snap,
                    "advanced_card_tmc": tmc_after,
                    "blocked": was_blocked,
                    "reason": reason,
                }
            )

        report = {
            "hardware": "NXP MIFARE DESFire EV3 8K",
            "reader": anchor.reader_name,
            "trials": trials,
            "blocked_count": blocked,
            "block_rate_pct": round((blocked / float(trials)) * 100.0, 2),
            "details": trial_logs,
        }
        output_report_json.parent.mkdir(parents=True, exist_ok=True)
        output_report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(
            f"[M2 Rollback] Live physical EV3 VM rollback block rate: "
            f"{blocked}/{trials} ({report['block_rate_pct']}%) -> {output_report_json}"
        )
        return report
    finally:
        anchor.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run physical DESFire EV3 M2 benchmark.")
    parser.add_argument("--tx", type=int, default=1000, help="Number of physical transactions.")
    parser.add_argument("--rollback-trials", type=int, default=10)
    parser.add_argument("--reader", type=str, default=None)
    args = parser.parse_args()

    run_physical_ev3_benchmark(num_transactions=args.tx, reader_filter=args.reader)
    run_live_vm_rollback_verification(trials=args.rollback_trials, reader_filter=args.reader)


if __name__ == "__main__":
    main()
