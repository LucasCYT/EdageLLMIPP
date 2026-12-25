"""Handy open-source CLI (`edgeip`) for clinical AI engineers to inspect, seal, and verify checkpoints.

Open-Core Boundary:
- Supports public research lossless baselines (`xor`, `perm_sign`), Sensitivity Cross-Layer selection,
  local simulated EV3 (`--mode sim`) for zero-hardware evaluation, and physical DESFire EV3 (`--mode ev3`).
- Commercial production features (fused CUDA/Triton kernels, vLLM/TensorRT serving plugins,
  native 4-bit packed-block masking, multi-hospital PKI/HSM & RelayTopUp) are intentionally excluded.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import secrets
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from core_framework import (
    AuthenticationFailedError,
    CardAbsentError,
    DualModeTokenFSM,
    HeadOnlySelector,
    InsufficientBalanceError,
    MaskingKeyEnvelope,
    MeteringMode,
    RollbackDetectedError,
    SensitivityCrossLayerSelector,
    SimulatedEV3CardState,
    TraceDrivenEV3Simulator,
    secure_zeroize,
    wrap_mask_key,
)
from core_framework.masking_contract import DepthBucket, SelectedParameterSpec
from masking_baselines import get_masking_algorithm, list_masking_algorithms

SUPPORTED_EXTENSIONS = (".npz", ".pt", ".pth", ".safetensors")


# ---------------------------------------------------------------------------
# Lightweight Multi-Format Checkpoint I/O (.npz always; .pt/.safetensors if installed)
# ---------------------------------------------------------------------------


def _load_checkpoint_tensors(path: Path) -> tuple[dict[str, np.ndarray], str]:
    """Load tensors into `{name: np.ndarray}` from `.npz`, `.pt`/`.pth`, or `.safetensors`."""
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            return {k: np.array(archive[k], copy=True) for k in archive.files}, "npz"

    if suffix == ".safetensors":
        try:
            from safetensors.numpy import load_file  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Loading `.safetensors` requires `safetensors` (`pip install safetensors`)."
            ) from exc
        raw = load_file(str(path))
        return {k: np.array(v, copy=True) for k, v in raw.items()}, "safetensors"

    if suffix in (".pt", ".pth"):
        try:
            import torch  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Loading `.pt`/`.pth` checkpoints requires PyTorch (`pip install torch`)."
            ) from exc
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
            state_dict = obj["state_dict"]
        elif isinstance(obj, dict):
            state_dict = obj
        else:
            raise ValueError(f"Unsupported PyTorch checkpoint structure in {path}; expected state_dict.")
        tensors: dict[str, np.ndarray] = {}
        for k, v in state_dict.items():
            if hasattr(v, "detach") and hasattr(v, "cpu"):
                tensors[str(k)] = v.detach().cpu().numpy().copy()
        if not tensors:
            raise ValueError(f"No tensor parameters found in {path}.")
        return tensors, "pt"

    raise ValueError(
        f"Unsupported checkpoint extension '{suffix}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
    )


def _save_checkpoint_tensors(tensors: dict[str, np.ndarray], path: Path, fmt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "npz":
        np.savez(path, **tensors)
        return
    if fmt == "safetensors":
        from safetensors.numpy import save_file  # type: ignore

        save_file({k: np.ascontiguousarray(v) for k, v in tensors.items()}, str(path))
        return
    if fmt == "pt":
        import torch  # type: ignore

        torch.save({k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in tensors.items()}, path)
        return
    raise ValueError(f"Unknown checkpoint format: {fmt}")


def _maskable_tensors(tensors: dict[str, np.ndarray]) -> list[tuple[str, np.ndarray]]:
    return [
        (name, arr)
        for name, arr in tensors.items()
        if arr.dtype in (np.float16, np.float32, np.int8) and arr.size > 0
    ]


def _tensor_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _select_specs(
    tensors: dict[str, np.ndarray],
    *,
    ratio_pct: float,
    selection: str,
) -> tuple[list[SelectedParameterSpec], int, int]:
    maskable = _maskable_tensors(tensors)
    total_elems = sum(int(arr.size) for _, arr in maskable)
    if total_elems == 0:
        raise ValueError("No floating-point/int8 tensors available for protection.")

    selector = (
        HeadOnlySelector(min_ndim=2)
        if selection == "head_only"
        else SensitivityCrossLayerSelector(min_ndim=2)
    )
    specs = selector.select_parameters(maskable, ratio_pct)
    protected_elems = sum(s.num_elements for s in specs)
    return specs, protected_elems, total_elems


# ---------------------------------------------------------------------------
# Simulated EV3 State Persistence (for Zero-Hardware Local Demo / Evaluation)
# ---------------------------------------------------------------------------


def _save_sim_card(card: SimulatedEV3CardState, path: Path) -> None:
    payload = {
        "uid_hex": card.uid.hex(),
        "auth_key_hex": card.auth_key.hex(),
        "unlock_secret_hex": card.unlock_secret.hex(),
        "tm_key_hex": card.tm_key.hex(),
        "value_balance": card.value_balance,
        "tmc_counter": card.tmc_counter,
        "card_present": card.card_present,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _load_sim_card(path: Path) -> SimulatedEV3CardState:
    data = json.loads(path.read_text(encoding="utf-8"))
    return SimulatedEV3CardState(
        uid=bytes.fromhex(data["uid_hex"]),
        auth_key=bytes.fromhex(data["auth_key_hex"]),
        unlock_secret=bytes.fromhex(data["unlock_secret_hex"]),
        tm_key=bytes.fromhex(data["tm_key_hex"]),
        value_balance=int(data["value_balance"]),
        tmc_counter=int(data["tmc_counter"]),
        card_present=bool(data.get("card_present", True)),
    )


def _load_envelope(path: Path) -> MaskingKeyEnvelope:
    d = json.loads(path.read_text(encoding="utf-8"))
    return MaskingKeyEnvelope(
        model_id=str(d["model_id"]),
        algorithm=str(d["algorithm"]),
        protect_ratio=float(d["protect_ratio"]),
        layer_selection=str(d["layer_selection"]),
        wrapped_mask_key=bytes.fromhex(d["wrapped_mask_key_hex"]),
        key_salt=bytes.fromhex(d["key_salt_hex"]),
        envelope_version=str(d.get("envelope_version", "1.0")),
    )


def _save_envelope(env: MaskingKeyEnvelope, path: Path) -> None:
    payload = {
        "envelope_version": env.envelope_version,
        "model_id": env.model_id,
        "algorithm": env.algorithm,
        "protect_ratio": env.protect_ratio,
        "layer_selection": env.layer_selection,
        "wrapped_mask_key_hex": env.wrapped_mask_key.hex(),
        "key_salt_hex": env.key_salt.hex(),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Subcommand Handlers
# ---------------------------------------------------------------------------


def cmd_demo_model(args: argparse.Namespace) -> int:
    """Create a realistic synthetic multi-layer clinical model checkpoint for instant testing."""
    out_path = Path(args.out)
    rng = np.random.default_rng(args.seed)
    dtype = np.float16 if args.dtype == "float16" else np.float32
    tensors = {
        "stem.conv1.weight": rng.normal(0.0, 0.04, size=(64, 3, 7, 7)).astype(dtype),
        "layer1.block0.conv1.weight": rng.normal(0.0, 0.03, size=(64, 64, 1, 1)).astype(dtype),
        "layer1.block0.conv2.weight": rng.normal(0.0, 0.03, size=(128, 64, 3, 3)).astype(dtype),
        "layer1.block1.conv.weight": rng.normal(0.0, 0.025, size=(256, 128, 3, 3)).astype(dtype),
        "layer2.block0.conv1.weight": rng.normal(0.0, 0.035, size=(128, 256, 1, 1)).astype(dtype),
        "layer2.block0.conv2.weight": rng.normal(0.0, 0.02, size=(256, 256, 3, 3)).astype(dtype),
        "layer3.block0.conv.weight": rng.normal(0.0, 0.02, size=(512, 256, 3, 3)).astype(dtype),
        "layer3.block1.conv.weight": rng.normal(0.0, 0.02, size=(512, 512, 3, 3)).astype(dtype),
        "layer4.attn.q_proj.weight": rng.normal(0.0, 0.02, size=(512, 512)).astype(dtype),
        "layer4.attn.v_proj.weight": rng.normal(0.0, 0.02, size=(512, 512)).astype(dtype),
        "head.classifier.weight": rng.normal(0.0, 0.05, size=(4, 512)).astype(dtype),
        "head.classifier.bias": np.zeros((4,), dtype=dtype),
    }
    fmt = "pt" if out_path.suffix.lower() in (".pt", ".pth") else (
        "safetensors" if out_path.suffix.lower() == ".safetensors" else "npz"
    )
    _save_checkpoint_tensors(tensors, out_path, fmt)
    total = sum(arr.size for arr in tensors.values())
    mb = sum(arr.nbytes for arr in tensors.values()) / (1024 * 1024)
    print(f"[edgeip] Created demo clinical checkpoint: {out_path} ({total:,} params, {mb:.2f} MB)")
    print(f"  Next: edgeip inspect {out_path} --ratio 3")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    """Inspect a checkpoint and report recommended 1%–5% cross-layer critical tensors."""
    model_path = Path(args.model)
    tensors, fmt = _load_checkpoint_tensors(model_path)
    specs, protected_elems, total_elems = _select_specs(
        tensors, ratio_pct=args.ratio, selection=args.selection
    )
    total_mb = sum(arr.nbytes for arr in tensors.values()) / (1024 * 1024)
    actual_pct = (protected_elems / total_elems) * 100.0

    print(f"\n[edgeip inspect] File: {model_path} (format={fmt})")
    print(f"  Total maskable params : {total_elems:,} ({total_mb:.2f} MB across {len(tensors)} tensors)")
    print(f"  Selection strategy    : {args.selection} (target={args.ratio:.1f}%)")
    print(f"  Selected for masking  : {len(specs)} tensors | {protected_elems:,} params ({actual_pct:.2f}%)")
    print("\n  Selected Critical Tensors:")
    for spec in specs:
        print(
            f"    - {spec.param_name:36s} | shape={spec.shape!s:18s} | "
            f"dtype={spec.dtype:7s} | bucket={spec.depth_bucket.value:7s} | "
            f"score={spec.sensitivity_score:.4f}"
        )
    print(
        "\n  [Clinical Rule of Thumb] CNN backbones (e.g., ResNet): 1%-3%; "
        "ViT / 7B LLM backbones: 3%-5%."
    )
    return 0


def cmd_seal(args: argparse.Namespace) -> int:
    """Seal 1%–5% critical layers of a checkpoint into a hardware-bound portable bundle."""
    t0 = time.perf_counter()
    model_path = Path(args.model)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tensors, fmt = _load_checkpoint_tensors(model_path)
    specs, protected_elems, total_elems = _select_specs(
        tensors, ratio_pct=args.ratio, selection=args.selection
    )
    masker = get_masking_algorithm(args.algo)
    mask_key = bytearray(secrets.token_bytes(32))

    # Obtain 32-byte card unlock secret from simulated or physical DESFire EV3 card
    sim_card_path = out_dir / "sim_card_state.json"
    if args.mode == "sim":
        card = SimulatedEV3CardState.create_default(initial_balance=args.balance, seed=args.seed)
        _save_sim_card(card, sim_card_path)
        unlock_secret = bytearray(card.unlock_secret)
        hardware_note = f"simulated_ev3 (initial_balance={args.balance}, state={sim_card_path.name})"
    else:
        from hardware_bench.desfire_ev3 import DESFireEV3Anchor

        anchor = DESFireEV3Anchor(reader_filter=args.reader, use_hardware_tmac=True)
        try:
            anchor.reset_auth_state()
            anchor.authenticate_ev2()
            receipt = anchor.debit_and_fetch_secret(1, secrets.token_bytes(16))
            unlock_secret = bytearray(receipt.unlock_secret)
            hardware_note = (
                f"physical_desfire_ev3 (reader={anchor.reader_name}, uid={anchor.uid_hex}, "
                f"provision_tmc={receipt.tmc_counter})"
            )
            receipt.zeroize()
        finally:
            anchor.close()

    try:
        envelope = wrap_mask_key(
            bytes(mask_key),
            unlock_secret,
            model_id=args.model_id or model_path.stem,
            algorithm=masker.algorithm_name,
            protect_ratio=float(args.ratio),
            layer_selection=args.selection,
        )

        # Record exact SHA-256 of each selected plaintext tensor before masking (for bit-exact audit)
        plain_hashes: dict[str, str] = {}
        sealed_hashes: dict[str, str] = {}
        for spec in specs:
            arr = np.ascontiguousarray(tensors[spec.param_name])
            plain_hashes[spec.param_name] = _tensor_sha256(arr)
            masked_bytes = masker.mask_bytes(
                arr.tobytes(),
                bytes(mask_key),
                spec.param_name,
                str(arr.dtype),
                tuple(arr.shape),
            )
            masked = np.frombuffer(masked_bytes, dtype=arr.dtype).reshape(arr.shape).copy()
            tensors[spec.param_name] = masked
            sealed_hashes[spec.param_name] = _tensor_sha256(masked)
    finally:
        secure_zeroize(mask_key)
        secure_zeroize(unlock_secret)

    ext = ".npz" if fmt == "npz" else (".safetensors" if fmt == "safetensors" else ".pt")
    sealed_path = out_dir / f"sealed_weights{ext}"
    _save_checkpoint_tensors(tensors, sealed_path, fmt)
    _save_envelope(envelope, out_dir / "key_envelope.json")

    manifest = {
        "schema_version": 1,
        "model_id": envelope.model_id,
        "source_file": model_path.name,
        "sealed_weights_file": sealed_path.name,
        "checkpoint_format": fmt,
        "algorithm": masker.algorithm_name,
        "layer_selection": args.selection,
        "target_protect_ratio_pct": float(args.ratio),
        "actual_protect_ratio_pct": round((protected_elems / total_elems) * 100.0, 4),
        "total_maskable_elements": total_elems,
        "protected_elements": protected_elems,
        "anchor_mode": args.mode,
        "hardware_info": hardware_note,
        "selected_specs": [
            {
                "param_name": s.param_name,
                "shape": list(s.shape),
                "dtype": s.dtype,
                "num_elements": s.num_elements,
                "sensitivity_score": round(s.sensitivity_score, 6),
                "depth_bucket": s.depth_bucket.value,
                "plaintext_sha256": plain_hashes[s.param_name],
                "sealed_sha256": sealed_hashes[s.param_name],
            }
            for s in specs
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(f"\n[edgeip seal] Sealed bundle created in {out_dir} ({elapsed_ms:.1f} ms)")
    print(f"  Protected : {len(specs)} tensors ({manifest['actual_protect_ratio_pct']:.2f}% of params)")
    print(f"  Algorithm : {masker.algorithm_name} | Selection: {args.selection}")
    print(f"  Hardware  : {hardware_note}")
    print(f"  Next      : edgeip verify {out_dir} --mode {args.mode}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    """Verify bit-exact authorized unmask, unauthorized corruption, and Fail-Closed rollback defense."""
    bundle_dir = Path(args.bundle)
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    envelope = _load_envelope(bundle_dir / "key_envelope.json")
    sealed_path = bundle_dir / manifest["sealed_weights_file"]
    tensors, _fmt = _load_checkpoint_tensors(sealed_path)
    masker = get_masking_algorithm(manifest["algorithm"])

    specs = [
        SelectedParameterSpec(
            param_name=item["param_name"],
            shape=tuple(int(x) for x in item["shape"]),
            dtype=str(item["dtype"]),
            num_elements=int(item["num_elements"]),
            sensitivity_score=float(item["sensitivity_score"]),
            depth_bucket=DepthBucket(item["depth_bucket"]),
        )
        for item in manifest["selected_specs"]
    ]
    expected_plain_hashes = {
        item["param_name"]: str(item["plaintext_sha256"]) for item in manifest["selected_specs"]
    }

    mode = args.mode or manifest.get("anchor_mode", "sim")
    metering_mode = MeteringMode.STRICT if args.batch_size == 1 else MeteringMode.BATCH

    # Check 1: Unauthorized weight integrity check (without card, sealed weights MUST differ from plaintext)
    corrupted_count = sum(
        1 for s in specs if _tensor_sha256(tensors[s.param_name]) != expected_plain_hashes[s.param_name]
    )
    if corrupted_count != len(specs):
        print("[FAIL] Sealed weights unexpectedly match plaintext without authorization!")
        return 1

    # Check 2: Authorized unmask via HardwareAnchor + DualModeTokenFSM
    sim_card_path = bundle_dir / "sim_card_state.json"
    if mode == "sim":
        card = _load_sim_card(sim_card_path)
        trace_path = Path(__file__).resolve().parents[1] / "hardware_bench" / "traces" / "ev3_1000tx_summary.json"
        if trace_path.is_file():
            anchor: Any = TraceDrivenEV3Simulator.from_trace_file(
                card, trace_path, inject_sleep=False, rng_seed=42
            )
        else:
            anchor = TraceDrivenEV3Simulator(card, inject_sleep=False, rng_seed=42)
    else:
        from hardware_bench.desfire_ev3 import DESFireEV3Anchor

        anchor = DESFireEV3Anchor(reader_filter=args.reader, use_hardware_tmac=True)

    try:
        fsm = DualModeTokenFSM(anchor, envelope, mode=metering_mode, batch_size=args.batch_size)
        t_u0 = time.perf_counter()
        with fsm.authorize_inference() as (ephemeral_k, token):
            key_bytes = bytes(ephemeral_k)
            exact_matches = 0
            for spec in specs:
                arr = np.ascontiguousarray(tensors[spec.param_name])
                restored_bytes = masker.unmask_bytes(
                    arr.tobytes(),
                    key_bytes,
                    spec.param_name,
                    str(arr.dtype),
                    tuple(arr.shape),
                )
                restored = np.frombuffer(restored_bytes, dtype=arr.dtype).reshape(arr.shape)
                if _tensor_sha256(restored) == expected_plain_hashes[spec.param_name]:
                    exact_matches += 1
        unmask_ms = (time.perf_counter() - t_u0) * 1000.0

        if exact_matches != len(specs):
            print(f"[FAIL] Bit-exact restoration mismatch: {exact_matches}/{len(specs)} tensors matched.")
            return 1

        if mode == "sim":
            _save_sim_card(card, sim_card_path)

        # Check 3: Fail-Closed Clinical Guard & VM Snapshot Rollback test (offline in sim mode)
        guard_summary = "skipped (physical card live check passed)"
        if mode == "sim":
            # 3a. NO_CARD
            c_absent = copy.deepcopy(card)
            c_absent.card_present = False
            try:
                DualModeTokenFSM(TraceDrivenEV3Simulator(c_absent), envelope).acquire_inference_key()
                raise AssertionError("NO_CARD was not blocked")
            except CardAbsentError:
                pass
            # 3b. WRONG_KEY
            c_wrong = copy.deepcopy(card)
            try:
                DualModeTokenFSM(
                    TraceDrivenEV3Simulator(c_wrong, host_auth_key=b"\x00" * 16), envelope
                ).acquire_inference_key()
                raise AssertionError("WRONG_KEY was not blocked")
            except AuthenticationFailedError:
                pass
            # 3c. ZERO_TOKEN
            c_zero = copy.deepcopy(card)
            c_zero.value_balance = 0
            try:
                DualModeTokenFSM(TraceDrivenEV3Simulator(c_zero), envelope).acquire_inference_key()
                raise AssertionError("ZERO_TOKEN was not blocked")
            except InsufficientBalanceError:
                pass
            # 3d. VM_SNAPSHOT_ROLLBACK
            c_rb = copy.deepcopy(card)
            c_rb.value_balance = max(c_rb.value_balance, 20)
            fsm_rb = DualModeTokenFSM(TraceDrivenEV3Simulator(c_rb), envelope, mode=MeteringMode.STRICT)
            with fsm_rb.authorize_inference():
                pass
            snap = fsm_rb.export_host_snapshot()
            with fsm_rb.authorize_inference():
                pass
            fsm_rb.restore_host_snapshot(snap)
            try:
                fsm_rb.acquire_inference_key()
                raise AssertionError("VM_SNAPSHOT_ROLLBACK was not blocked")
            except RollbackDetectedError:
                pass
            guard_summary = "4/4 PASS (NO_CARD, WRONG_KEY, ZERO_TOKEN, VM_SNAPSHOT_ROLLBACK blocked)"

        audit = anchor.get_audit_state()
        print(f"\n[edgeip verify] ALL CHECKS PASSED ({bundle_dir})")
        print(f"  1. Unauthorized Seal Check : PASS ({corrupted_count}/{len(specs)} protected tensors obfuscated)")
        print(f"  2. Authorized Unmask Check : PASS ({exact_matches}/{len(specs)} bit-exact SHA-256 match, L_inf=0.0, {unmask_ms:.1f} ms)")
        print(f"  3. Fail-Closed & Rollback  : {guard_summary}")
        print(
            f"  4. Hardware Audit Receipt  : TMC={token.batch_tmc} | TMV={token.batch_tmv_hex} | "
            f"Balance={audit.remaining_balance} | SubToken={token.sub_token_hex[:16]}..."
        )
        return 0
    finally:
        if hasattr(anchor, "close"):
            anchor.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="edgeip",
        description="EdgeLLM-IP-Protection CLI: inspect, seal, and verify clinical AI checkpoints.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo-model", help="Generate a tiny synthetic clinical checkpoint for testing.")
    p_demo.add_argument("--out", default="demo_clinical_model.npz", help="Output path (.npz, .pt, or .safetensors).")
    p_demo.add_argument("--dtype", choices=("float16", "float32"), default="float32")
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.set_defaults(func=cmd_demo_model)

    p_ins = sub.add_parser("inspect", help="Inspect a checkpoint and recommend 1%–5% critical layers.")
    p_ins.add_argument("model", help="Path to .npz, .pt/.pth, or .safetensors checkpoint.")
    p_ins.add_argument("--ratio", type=float, default=3.0, help="Target protection ratio %% (default: 3.0).")
    p_ins.add_argument(
        "--selection",
        choices=("sensitivity_cross_layer", "head_only"),
        default="sensitivity_cross_layer",
    )
    p_ins.set_defaults(func=cmd_inspect)

    p_seal = sub.add_parser("seal", help="Seal 1%–5% critical weights into a hardware-bound bundle.")
    p_seal.add_argument("model", help="Path to plaintext .npz, .pt/.pth, or .safetensors checkpoint.")
    p_seal.add_argument("--out", required=True, help="Output bundle directory.")
    p_seal.add_argument("--ratio", type=float, default=3.0, help="Target protection ratio %% (default: 3.0).")
    p_seal.add_argument("--algo", choices=list_masking_algorithms(), default="xor")
    p_seal.add_argument(
        "--selection",
        choices=("sensitivity_cross_layer", "head_only"),
        default="sensitivity_cross_layer",
    )
    p_seal.add_argument("--mode", choices=("sim", "ev3"), default="sim", help="sim (offline demo) or ev3 (physical card).")
    p_seal.add_argument("--balance", type=int, default=1000, help="Initial simulated card credits (--mode sim).")
    p_seal.add_argument("--model-id", default=None, help="Optional model identifier bound into AES-GCM AAD.")
    p_seal.add_argument("--seed", type=int, default=42)
    p_seal.add_argument("--reader", default=None, help="Optional PC/SC reader filter for --mode ev3.")
    p_seal.set_defaults(func=cmd_seal)

    p_ver = sub.add_parser("verify", help="Verify bit-exact unmasking, unauthorized corruption, and rollback defense.")
    p_ver.add_argument("bundle", help="Path to sealed bundle directory created by `edgeip seal`.")
    p_ver.add_argument("--mode", choices=("sim", "ev3"), default=None, help="Override anchor mode (defaults to manifest).")
    p_ver.add_argument("--batch-size", type=int, default=1, help="1=Strict Mode (imaging), >1=Batch Mode (LLM).")
    p_ver.add_argument("--reader", default=None, help="Optional PC/SC reader filter for --mode ev3.")
    p_ver.set_defaults(func=cmd_verify)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
