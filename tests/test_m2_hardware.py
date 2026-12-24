"""M2 verification suite: DESFire EV3 crypto primitives, physical trace integrity & simulator calibration."""

from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from core_framework import HardwareTraceSummary, SimulatedEV3CardState, TraceDrivenEV3Simulator
from hardware_bench.desfire_crypto import (
    Ev2Session,
    aes_cbc_decrypt,
    aes_ecb_encrypt,
    pad80_always,
    rotl1,
    truncate_ev2_mac,
    unpad80,
)
from hardware_bench.desfire_ev3 import ACADEMIC_RESEARCH_AID, DESFireEV3Client

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_TRACE_PATH = REPO_ROOT / "hardware_bench" / "traces" / "ev3_1000tx_raw.csv"
SUMMARY_PATH = REPO_ROOT / "hardware_bench" / "traces" / "ev3_1000tx_summary.json"
ROLLBACK_REPORT_PATH = REPO_ROOT / "hardware_bench" / "traces" / "ev3_vm_rollback_report.json"


def test_pad80_always_and_unpad80_roundtrip() -> None:
    for length in (0, 1, 7, 15, 16, 17, 31, 32):
        payload = bytes(range(length))
        padded = pad80_always(payload, 16)
        assert len(padded) % 16 == 0
        assert len(padded) > len(payload)  # Always appends at least 0x80
        assert unpad80(padded) == payload


def test_truncate_ev2_mac_extracts_odd_bytes() -> None:
    full = bytes(range(16))
    assert truncate_ev2_mac(full) == bytes((1, 3, 5, 7, 9, 11, 13, 15))
    with pytest.raises(ValueError):
        truncate_ev2_mac(b"\x00" * 8)


def test_ev2_session_key_derivation_and_cipher() -> None:
    app_key = bytes(range(16))
    rnd_a = bytes(range(16, 32))
    rnd_b = bytes(range(32, 48))
    ti = b"\x11\x22\x33\x44"

    session = Ev2Session.derive(
        key_no=1,
        app_key=app_key,
        rnd_a=rnd_a,
        rnd_b=rnd_b,
        ti=ti,
    )
    assert len(session.k_enc) == 16
    assert len(session.k_mac) == 16
    assert session.k_enc != session.k_mac
    assert rotl1(b"\x01\x02\x03") == b"\x02\x03\x01"

    plain = b"clinical-unlock-secret-32-bytes!"
    enc = session.encrypt_cmd_data(plain)
    assert len(enc) == 48  # 32 bytes + mandatory 0x80 + 15 zero bytes
    # Decrypt using exact command IV (0xA5 0x5A)
    iv = aes_ecb_encrypt(session.k_enc, b"\xa5\x5a" + ti + session.ctr_le16() + b"\x00" * 8)
    assert unpad80(aes_cbc_decrypt(session.k_enc, iv, enc)) == plain


def test_desfire_crc32_non_inverted_and_cleanroom_aid() -> None:
    # Standard IEEE CRC32 of b"" is 0x00000000; DESFire CRC32 omits final XOR -> 0xFFFFFFFF
    assert DESFireEV3Client._desfire_crc32(b"") == 0xFFFFFFFF
    assert ACADEMIC_RESEARCH_AID == 0xED6E01


@pytest.mark.skipif(not SUMMARY_PATH.exists(), reason="Physical M2 EV3 trace not yet generated.")
def test_physical_ev3_trace_integrity_and_simulator_calibration() -> None:
    # 1. Verify raw CSV schema & monotonicity
    assert RAW_TRACE_PATH.exists()
    with RAW_TRACE_PATH.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 4000
    full_rows = [r for r in rows if r["op_type"] == "full_cycle"]
    assert len(full_rows) == 1000
    assert all(r["status"] == "ok" for r in rows)

    tmcs = [int(r["tmc_counter"]) for r in full_rows]
    balances = [int(r["remaining_balance"]) for r in full_rows]
    assert all(b > a for a, b in itertools.pairwise(tmcs)), "TMC must strictly increase"
    assert all(
        b == a - 1 for a, b in itertools.pairwise(balances)
    ), "Value File balance must decrease by exactly 1 per debit"

    # 2. Verify summary JSON & <5% simulator calibration fidelity (M2 acceptance criterion)
    summary = HardwareTraceSummary.from_json(SUMMARY_PATH)
    assert summary.sample_count == 1000
    assert "DESFire_EV3" in summary.source_hardware
    assert summary.mean > 0.0
    assert summary.p50 <= summary.p95 <= summary.p99

    card = SimulatedEV3CardState.create_default(initial_balance=5000, seed=123)
    sim = TraceDrivenEV3Simulator.from_trace_file(
        card,
        SUMMARY_PATH,
        inject_sleep=False,
        rng_seed=123,
    )
    sim.authenticate_ev2()
    sampled = [
        sim.debit_and_fetch_secret(1, i.to_bytes(16, "big")).latency_ms for i in range(2000)
    ]
    sim_mean = float(np.mean(sampled))
    sim_std = float(np.std(sampled, ddof=1))

    mean_rel_err = abs(sim_mean - summary.mean) / summary.mean
    std_rel_err = abs(sim_std - summary.std) / max(summary.std, 1e-6)
    assert mean_rel_err < 0.05, f"Simulator mean drift {mean_rel_err:.3%} >= 5%"
    assert std_rel_err < 0.05, f"Simulator std drift {std_rel_err:.3%} >= 5%"

    # 3. Verify 100% live VM snapshot rollback block rate
    assert ROLLBACK_REPORT_PATH.exists()
    report = json.loads(ROLLBACK_REPORT_PATH.read_text(encoding="utf-8"))
    assert report["trials"] >= 10
    assert report["blocked_count"] == report["trials"]
    assert report["block_rate_pct"] == 100.0
