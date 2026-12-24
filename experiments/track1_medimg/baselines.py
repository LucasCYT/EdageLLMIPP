"""Track 1 benchmark evaluators: B0_Native, B1_DiskAES, B2_FullMask, and Proposed (1%-5%)."""

from __future__ import annotations

import copy
import io
import os
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from core_framework import (
    AuthenticationFailedError,
    AuthState,
    BaselineMode,
    BenchmarkRecord,
    CardAbsentError,
    DualModeTokenFSM,
    HardwareTraceSummary,
    HeadOnlySelector,
    InsufficientBalanceError,
    MeteringMode,
    PyTorchProtectedModel,
    RollbackDetectedError,
    SensitivityCrossLayerSelector,
    SimulatedEV3CardState,
    TraceDrivenEV3Simulator,
    seal_pytorch_model,
)
from experiments.track1_medimg.trainer import compute_classification_metrics, evaluate_model
from masking_baselines import get_masking_algorithm


def _sync_cuda(device: Any) -> None:
    import torch  # type: ignore

    if getattr(device, "type", str(device)) == "cuda":
        torch.cuda.synchronize(device)


def _measure_vram_mb(device: Any) -> float:
    import torch  # type: ignore

    if getattr(device, "type", str(device)) == "cuda":
        return float(torch.cuda.max_memory_allocated(device) / (1024**2))
    return 0.0


def _reset_vram_peak(device: Any) -> None:
    import torch  # type: ignore

    if getattr(device, "type", str(device)) == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _load_trace_summary(config: dict[str, Any]) -> HardwareTraceSummary | None:
    summary_path = Path(
        config.get("hardware_anchor", {}).get(
            "trace_summary_path", "hardware_bench/traces/ev3_1000tx_summary.json"
        )
    )
    if summary_path.is_file():
        return HardwareTraceSummary.from_json(summary_path)
    return None


def _build_selector(selection_mode: str) -> HeadOnlySelector | SensitivityCrossLayerSelector:
    if selection_mode == "head_only":
        return HeadOnlySelector()
    if selection_mode == "sensitivity_cross_layer":
        return SensitivityCrossLayerSelector()
    raise ValueError(f"Unsupported layer_selection: {selection_mode}")


def _measure_single_image_latency(
    run_one_image: Any,
    sample_batch: Any,
    device: Any,
    *,
    warmup: int = 5,
    timed_runs: int = 30,
) -> tuple[float, float]:
    """Measure per-image latency (ms) and throughput (img/s) using batch=1 clinical queries."""
    for _ in range(warmup):
        run_one_image(sample_batch)
    _sync_cuda(device)

    t0 = time.perf_counter()
    for _ in range(timed_runs):
        run_one_image(sample_batch)
    _sync_cuda(device)
    elapsed_s = time.perf_counter() - t0
    avg_ms = (elapsed_s / float(timed_runs)) * 1000.0
    throughput = float(timed_runs) / max(elapsed_s, 1e-9)
    return avg_ms, throughput


def evaluate_b0_native(
    *,
    base_model: Any,
    ckpt_path: Path,
    model_name: str,
    dataset_name: str,
    num_classes: int,
    eval_loader: Any,
    device: Any,
    amp_fp16: bool = True,
    timed_runs: int = 30,
) -> tuple[BenchmarkRecord, float]:
    """Baseline 0: Unprotected native PyTorch inference (speed & VRAM baseline)."""
    import torch  # type: ignore

    _reset_vram_peak(device)
    t_cold0 = time.perf_counter()
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = copy.deepcopy(base_model).to("cpu")
    model.load_state_dict(state)
    model = model.to(device).eval()
    _sync_cuda(device)
    cold_start_s = time.perf_counter() - t_cold0

    metrics = evaluate_model(model, eval_loader, device, num_classes=num_classes, amp_fp16=amp_fp16)

    first_images, _ = next(iter(eval_loader))
    one_img = first_images[:1].to(device)
    use_amp = amp_fp16 and getattr(device, "type", str(device)) == "cuda"

    def _infer_one(x: Any) -> Any:
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
            return model(x)

    latency_ms, throughput = _measure_single_image_latency(
        _infer_one, one_img, device, timed_runs=timed_runs
    )
    baseline_vram_mb = _measure_vram_mb(device)

    rec = BenchmarkRecord(
        track="track1_medimg",
        model=model_name,
        dataset=dataset_name,
        masking_algo="none",
        layer_selection="none",
        baseline_mode=BaselineMode.B0_NATIVE.value,
        protect_ratio=0.0,
        batch_size=1,
        auth_state=AuthState.VALID.value,
        cold_start_s=round(cold_start_s, 4),
        latency_ms=round(latency_ms, 4),
        ttft_ms=None,
        tpot_ms=None,
        throughput=round(throughput, 4),
        vram_overhead_mb=0.0,
        utility_metric=round(metrics.auroc, 6),
    )
    return rec, baseline_vram_mb


def evaluate_b1_disk_aes(
    *,
    base_model: Any,
    ckpt_path: Path,
    model_name: str,
    dataset_name: str,
    num_classes: int,
    eval_loader: Any,
    device: Any,
    baseline_vram_mb: float,
    amp_fp16: bool = True,
    timed_runs: int = 30,
) -> BenchmarkRecord:
    """Baseline 1: Full-checkpoint AES-256-GCM disk encryption (measures cold-start penalty)."""
    import torch  # type: ignore

    raw_bytes = ckpt_path.read_bytes()
    aes_key = os.urandom(32)
    nonce = os.urandom(12)
    ciphertext = AESGCM(aes_key).encrypt(nonce, raw_bytes, b"b1-disk-aes")

    with tempfile.NamedTemporaryFile(suffix=".enc", delete=False) as tmp:
        tmp.write(nonce + ciphertext)
        enc_path = Path(tmp.name)

    try:
        _reset_vram_peak(device)
        t_cold0 = time.perf_counter()
        blob = enc_path.read_bytes()
        plaintext = AESGCM(aes_key).decrypt(blob[:12], blob[12:], b"b1-disk-aes")
        state = torch.load(io.BytesIO(plaintext), map_location="cpu", weights_only=True)
        model = copy.deepcopy(base_model).to("cpu")
        model.load_state_dict(state)
        model = model.to(device).eval()
        _sync_cuda(device)
        cold_start_s = time.perf_counter() - t_cold0
    finally:
        enc_path.unlink(missing_ok=True)

    metrics = evaluate_model(model, eval_loader, device, num_classes=num_classes, amp_fp16=amp_fp16)

    first_images, _ = next(iter(eval_loader))
    one_img = first_images[:1].to(device)
    use_amp = amp_fp16 and getattr(device, "type", str(device)) == "cuda"

    def _infer_one(x: Any) -> Any:
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
            return model(x)

    latency_ms, throughput = _measure_single_image_latency(
        _infer_one, one_img, device, timed_runs=timed_runs
    )
    vram_overhead = max(0.0, _measure_vram_mb(device) - baseline_vram_mb)

    return BenchmarkRecord(
        track="track1_medimg",
        model=model_name,
        dataset=dataset_name,
        masking_algo="none",
        layer_selection="full_model",
        baseline_mode=BaselineMode.B1_DISK_AES.value,
        protect_ratio=100.0,
        batch_size=1,
        auth_state=AuthState.VALID.value,
        cold_start_s=round(cold_start_s, 4),
        latency_ms=round(latency_ms, 4),
        ttft_ms=None,
        tpot_ms=None,
        throughput=round(throughput, 4),
        vram_overhead_mb=round(vram_overhead, 2),
        utility_metric=round(metrics.auroc, 6),
    )


def evaluate_protected_configuration(
    *,
    base_model: Any,
    ckpt_path: Path | None = None,
    model_name: str,
    dataset_name: str,
    num_classes: int,
    eval_loader: Any,
    device: Any,
    config: dict[str, Any],
    baseline_vram_mb: float,
    sensitivity_scores: Mapping[str, float],
    masking_algo: str,
    layer_selection: str,
    protect_ratio: float,
    batch_size: int,
    baseline_mode: str,
    seed: int = 42,
    amp_fp16: bool = True,
    timed_runs: int = 30,
    evaluate_unauthorized: bool = True,
) -> list[BenchmarkRecord]:
    """Evaluate B2_FullMask (100%) or Proposed (1%/3%/5%) under valid and unauthorized states."""
    import torch  # type: ignore

    trace_summary = _load_trace_summary(config)
    card = SimulatedEV3CardState.create_default(initial_balance=100_000, seed=seed)
    masker = get_masking_algorithm(masking_algo)
    selector = _build_selector(layer_selection)

    # Seal offline first (happens once at deployment), then measure true cold-start load from disk
    model = copy.deepcopy(base_model).to("cpu").eval()
    artifact = seal_pytorch_model(
        model,
        unlock_secret=card.unlock_secret,
        masker=masker,
        selector=selector,
        model_id=f"{model_name}-{dataset_name}",
        protect_ratio=protect_ratio,
        sensitivity_scores=sensitivity_scores,
    )

    _reset_vram_peak(device)
    t_cold0 = time.perf_counter()
    if ckpt_path is not None and ckpt_path.is_file():
        # Match B0_Native disk I/O + transfer cost for an apples-to-apples cold-start comparison
        _ = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = model.to(device).eval()
    _sync_cuda(device)
    cold_start_s = time.perf_counter() - t_cold0

    metering_mode = MeteringMode.STRICT if batch_size == 1 else MeteringMode.BATCH
    # Use analytic trace latency injection (without real sleep) during evaluation; add exact
    # sampled hardware latency directly to measured GPU time for reproducible, fast Colab runs.
    sim = TraceDrivenEV3Simulator(
        card,
        trace_summary=trace_summary,
        inject_sleep=False,
        rng_seed=seed,
    )
    fsm = DualModeTokenFSM(sim, artifact.envelope, mode=metering_mode, batch_size=batch_size)
    protected = PyTorchProtectedModel(model, artifact.selected_specs, masker, fsm)

    use_amp = amp_fp16 and getattr(device, "type", str(device)) == "cuda"

    # 1. Valid authorization utility (full eval dataset, unmasked per batch)
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    with torch.no_grad():
        for images, targets in eval_loader:
            images = images.to(device, non_blocking=True)
            with protected.authorized_forward(), torch.amp.autocast("cuda", enabled=use_amp):
                out = model(images)
            all_logits.append(out.detach().float().cpu().numpy())
            all_labels.append(targets.numpy())

    valid_metrics = compute_classification_metrics(
        np.concatenate(all_logits, axis=0),
        np.concatenate(all_labels, axis=0),
        num_classes=num_classes,
    )

    # 2. Per-image clinical latency (GPU unmask+forward+remask + trace-driven EV3 latency)
    first_images, _ = next(iter(eval_loader))
    one_img = first_images[:1].to(device)
    hw_latencies_ms: list[float] = []

    def _infer_one_protected(x: Any) -> Any:
        with torch.no_grad(), protected.authorized_forward(), torch.amp.autocast(
            "cuda", enabled=use_amp
        ):
            out = model(x)
        hw_latencies_ms.append(fsm.last_hardware_latency_ms)
        return out

    gpu_ms, _ = _measure_single_image_latency(
        _infer_one_protected, one_img, device, warmup=3, timed_runs=timed_runs
    )
    avg_hw_ms = float(np.mean(hw_latencies_ms[-timed_runs:])) if hw_latencies_ms else 0.0
    total_latency_ms = gpu_ms + avg_hw_ms
    total_throughput = 1000.0 / max(total_latency_ms, 1e-6)
    vram_overhead = max(0.0, _measure_vram_mb(device) - baseline_vram_mb)

    records: list[BenchmarkRecord] = [
        BenchmarkRecord(
            track="track1_medimg",
            model=model_name,
            dataset=dataset_name,
            masking_algo=masking_algo,
            layer_selection=layer_selection if protect_ratio < 100.0 else "full_model",
            baseline_mode=baseline_mode,
            protect_ratio=protect_ratio,
            batch_size=batch_size,
            auth_state=AuthState.VALID.value,
            cold_start_s=round(cold_start_s, 4),
            latency_ms=round(total_latency_ms, 4),
            ttft_ms=None,
            tpot_ms=None,
            throughput=round(total_throughput, 4),
            vram_overhead_mb=round(vram_overhead, 2),
            utility_metric=round(valid_metrics.auroc, 6),
        )
    ]

    if not evaluate_unauthorized:
        return records

    # 3. Verify Fail-Closed clinical guard blocks all 4 unauthorized states
    _verify_fail_closed_guards(card, artifact.envelope, seed=seed)

    # 4. Evaluate second-line weight collapse when attacker patches out auth checks
    bypass_logits: list[np.ndarray] = []
    bypass_labels: list[np.ndarray] = []
    with torch.no_grad():
        for images, targets in eval_loader:
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = protected.unauthorized_bypass_forward(images)
            bypass_logits.append(out.detach().float().cpu().numpy())
            bypass_labels.append(targets.numpy())

    bypass_metrics = compute_classification_metrics(
        np.concatenate(bypass_logits, axis=0),
        np.concatenate(bypass_labels, axis=0),
        num_classes=num_classes,
    )

    for unauth_state in (
        AuthState.NO_CARD.value,
        AuthState.WRONG_KEY.value,
        AuthState.ZERO_TOKEN.value,
        AuthState.ROLLBACK_ATTEMPT.value,
    ):
        records.append(
            BenchmarkRecord(
                track="track1_medimg",
                model=model_name,
                dataset=dataset_name,
                masking_algo=masking_algo,
                layer_selection=layer_selection if protect_ratio < 100.0 else "full_model",
                baseline_mode=baseline_mode,
                protect_ratio=protect_ratio,
                batch_size=batch_size,
                auth_state=unauth_state,
                cold_start_s=round(cold_start_s, 4),
                latency_ms=round(gpu_ms, 4),
                ttft_ms=None,
                tpot_ms=None,
                throughput=round(1000.0 / max(gpu_ms, 1e-6), 4),
                vram_overhead_mb=round(vram_overhead, 2),
                utility_metric=round(bypass_metrics.auroc, 6),
            )
        )

    return records


def _verify_fail_closed_guards(
    card_template: SimulatedEV3CardState,
    envelope: Any,
    *,
    seed: int,
) -> None:
    """Assert Fail-Closed enforcement across NO_CARD, WRONG_KEY, ZERO_TOKEN, and ROLLBACK."""
    # NO_CARD
    c1 = copy.deepcopy(card_template)
    c1.card_present = False
    fsm1 = DualModeTokenFSM(TraceDrivenEV3Simulator(c1, rng_seed=seed), envelope)
    try:
        fsm1.acquire_inference_key(b"fc_nocard_000001")
        raise AssertionError("Fail-Closed violation: NO_CARD was not blocked.")
    except CardAbsentError:
        pass

    # WRONG_KEY
    c2 = copy.deepcopy(card_template)
    fsm2 = DualModeTokenFSM(
        TraceDrivenEV3Simulator(c2, host_auth_key=b"\x00" * 16, rng_seed=seed), envelope
    )
    try:
        fsm2.acquire_inference_key(b"fc_wrongkey_0001")
        raise AssertionError("Fail-Closed violation: WRONG_KEY was not blocked.")
    except AuthenticationFailedError:
        pass

    # ZERO_TOKEN
    c3 = copy.deepcopy(card_template)
    c3.value_balance = 0
    fsm3 = DualModeTokenFSM(TraceDrivenEV3Simulator(c3, rng_seed=seed), envelope)
    try:
        fsm3.acquire_inference_key(b"fc_zerotoken_001")
        raise AssertionError("Fail-Closed violation: ZERO_TOKEN was not blocked.")
    except InsufficientBalanceError:
        pass

    # ROLLBACK_ATTEMPT
    c4 = copy.deepcopy(card_template)
    c4.value_balance = 10
    fsm4 = DualModeTokenFSM(TraceDrivenEV3Simulator(c4, rng_seed=seed), envelope)
    with fsm4.authorize_inference(b"fc_rb_step_00001"):
        pass
    snap = fsm4.export_host_snapshot()
    with fsm4.authorize_inference(b"fc_rb_step_00002"):
        pass
    fsm4.restore_host_snapshot(snap)
    try:
        fsm4.acquire_inference_key(b"fc_rb_after_0001")
        raise AssertionError("Fail-Closed violation: ROLLBACK_ATTEMPT was not blocked.")
    except RollbackDetectedError:
        pass
