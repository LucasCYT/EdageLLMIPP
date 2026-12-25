"""End-to-end tests for the handy `edgeip` CLI (demo-model, inspect, seal, verify)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core_framework.cli import main


@pytest.mark.parametrize("algo", ["xor", "perm_sign"])
@pytest.mark.parametrize("batch_size", [1, 10])
def test_edgeip_cli_end_to_end_sim_workflow(tmp_path: Path, algo: str, batch_size: int) -> None:
    model_path = tmp_path / "clinic_resnet.npz"
    bundle_dir = tmp_path / f"sealed_{algo}_bs{batch_size}"

    # 1. Generate synthetic clinical checkpoint
    assert main(["demo-model", "--out", str(model_path), "--dtype", "float16"]) == 0
    assert model_path.is_file()

    # 2. Inspect recommended 1%-5% cross-layer critical tensors
    assert main(["inspect", str(model_path), "--ratio", "3.0"]) == 0

    # 3. Seal into hardware-bound bundle (offline simulated EV3)
    assert (
        main(
            [
                "seal",
                str(model_path),
                "--out",
                str(bundle_dir),
                "--ratio",
                "3.0",
                "--algo",
                algo,
                "--mode",
                "sim",
                "--balance",
                "200",
            ]
        )
        == 0
    )
    assert (bundle_dir / "sealed_weights.npz").is_file()
    assert (bundle_dir / "key_envelope.json").is_file()
    assert (bundle_dir / "manifest.json").is_file()
    assert (bundle_dir / "sim_card_state.json").is_file()

    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["algorithm"] == algo
    assert len(manifest["selected_specs"]) >= 1
    assert manifest["actual_protect_ratio_pct"] > 0.0

    # 4. Verify unauthorized corruption + authorized bit-exact unmask + Fail-Closed rollback defense
    assert main(["verify", str(bundle_dir), "--mode", "sim", "--batch-size", str(batch_size)]) == 0

    # Card balance must have persisted decremented state
    sim_state = json.loads((bundle_dir / "sim_card_state.json").read_text(encoding="utf-8"))
    assert sim_state["tmc_counter"] == 1
    assert sim_state["value_balance"] == 200 - batch_size


def test_edgeip_verify_detects_tampered_envelope(tmp_path: Path) -> None:
    model_path = tmp_path / "clinic_vit.npz"
    bundle_dir = tmp_path / "sealed_tamper"

    assert main(["demo-model", "--out", str(model_path)]) == 0
    assert main(["seal", str(model_path), "--out", str(bundle_dir), "--algo", "xor", "--mode", "sim"]) == 0

    # Tamper with AAD metadata (e.g., model_id or ciphertext byte) -> must fail closed
    env_path = bundle_dir / "key_envelope.json"
    env = json.loads(env_path.read_text(encoding="utf-8"))
    raw_ct = bytearray.fromhex(env["wrapped_mask_key_hex"])
    raw_ct[0] ^= 0xFF
    env["wrapped_mask_key_hex"] = raw_ct.hex()
    env_path.write_text(json.dumps(env, indent=2), encoding="utf-8")

    with pytest.raises(Exception):  # noqa: B017
        main(["verify", str(bundle_dir), "--mode", "sim"])
