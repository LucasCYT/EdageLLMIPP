"""Track 2 clinical LLM evaluator: Cold Start, TTFT, TPOT, VRAM, Accuracy & Collapse."""

from __future__ import annotations

import copy
import gc
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from core_framework import (
    AuthenticationFailedError,
    AuthState,
    BaselineMode,
    BenchmarkRecord,
    CardAbsentError,
    DepthBucket,
    DualModeTokenFSM,
    HardwareTraceSummary,
    HeadOnlySelector,
    InsufficientBalanceError,
    MeteringMode,
    PyTorchProtectedModel,
    RollbackDetectedError,
    SelectedParameterSpec,
    SensitivityCrossLayerSelector,
    SimulatedEV3CardState,
    TraceDrivenEV3Simulator,
    seal_pytorch_model,
)
from experiments.track2_llm_lora.llm_loader import (
    LoadedLLMRuntime,
    ParameterBackupGuard,
    measure_disk_aes_decryption_overhead_s,
)
from experiments.track2_llm_lora.qa_loaders import MedicalQAItem
from masking_baselines import get_masking_algorithm


@dataclass(frozen=True)
class LLMGenerationTiming:
    """Measured per-request LLM serving latency metrics."""

    ttft_ms: float
    tpot_ms: float
    throughput_tok_s: float
    sample_output_preview: str


def _sync_cuda(device: Any) -> None:
    import torch  # type: ignore

    if getattr(device, "type", str(device)) == "cuda":
        torch.cuda.synchronize(device)


def _reset_vram_peak(device: Any) -> None:
    import torch  # type: ignore

    if getattr(device, "type", str(device)) == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _peak_vram_mb(device: Any) -> float:
    import torch  # type: ignore

    if getattr(device, "type", str(device)) == "cuda":
        return float(torch.cuda.max_memory_allocated(device) / (1024**2))
    return 0.0


def _load_trace_summary(config: dict[str, Any]) -> HardwareTraceSummary | None:
    path = Path(
        config.get("hardware_anchor", {}).get(
            "trace_summary_path", "hardware_bench/traces/ev3_1000tx_summary.json"
        )
    )
    return HardwareTraceSummary.from_json(path) if path.is_file() else None


def resolve_choice_token_ids(tokenizer: Any, choice_labels: tuple[str, ...]) -> list[int]:
    """Map answer labels ('A'..'D' or 'yes'/'no'/'maybe') to single candidate token IDs."""
    token_ids: list[int] = []
    for label in choice_labels:
        # Leading space matches causal LM tokenization immediately following 'Answer:'
        ids = tokenizer.encode(f" {label}", add_special_tokens=False)
        if not ids:
            ids = tokenizer.encode(label, add_special_tokens=False)
        token_ids.append(int(ids[0]))
    return token_ids


def score_qa_logits(last_token_logits: np.ndarray, choice_token_ids: Sequence[int]) -> int:
    """Return index of the highest-logit answer option (deterministic, bit-exact comparable)."""
    option_scores = [float(last_token_logits[tid]) for tid in choice_token_ids]
    return int(np.argmax(option_scores))


def _filter_maskable_named_parameters(model: Any) -> list[tuple[str, Any]]:
    """Return floating-point parameters safe for bit-exact masking (skips packed 4-bit uint8)."""
    import torch  # type: ignore

    maskable: list[tuple[str, Any]] = []
    for name, param in model.named_parameters():
        if param.dtype in (torch.float16, torch.bfloat16, torch.float32):
            maskable.append((name, param))
    return maskable


def _compute_llm_priority_scores(
    named_params: list[tuple[str, Any]],
    target_modules: Sequence[str],
    *,
    max_single_tensor_elements: int | None = None,
) -> dict[str, float]:
    """Score LLM parameters prioritizing LoRA adapters and cross-layer attention projections."""
    import torch  # type: ignore

    scores: dict[str, float] = {}
    targets_lower = tuple(t.lower() for t in target_modules)
    for name, param in named_params:
        lname = name.lower()
        numel = int(param.numel())
        with torch.no_grad():
            rms = float(param.detach().float().pow(2).mean().sqrt().item()) if numel > 0 else 0.0
        # Penalize oversized monoliths (e.g. 545M lm_head/embed) when budget is 1%-5%
        if max_single_tensor_elements is not None and numel > max_single_tensor_elements:
            scores[name] = rms * 1e-4
            continue
        if "lora_a" in lname or "lora_b" in lname:
            boost = 100.0
        elif any(t in lname for t in targets_lower) and "lm_head" not in lname and "embed" not in lname:
            boost = 10.0
        else:
            boost = 1.0
        scores[name] = rms * boost
    return scores


def _measure_ttft_tpot_single_prompt(
    model: Any,
    tokenizer: Any,
    prompt: str,
    device: Any,
    *,
    max_new_tokens: int = 64,
    pre_hook_latency_ms: float = 0.0,
) -> LLMGenerationTiming:
    """Measure Prefill TTFT (ms) and greedy KV-cache Decode TPOT (ms) for one clinical prompt."""
    import torch  # type: ignore

    encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=768)
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    _sync_cuda(device)
    t_prefill0 = time.perf_counter()
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
    _sync_cuda(device)
    prefill_ms = (time.perf_counter() - t_prefill0) * 1000.0

    past_key_values = outputs.past_key_values
    next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    generated_ids: list[int] = [int(next_token.item())]

    decode_steps = max(1, max_new_tokens - 1)
    _sync_cuda(device)
    t_dec0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(decode_steps):
            out_step = model(input_ids=next_token, past_key_values=past_key_values, use_cache=True)
            past_key_values = out_step.past_key_values
            next_token = out_step.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            tok_id = int(next_token.item())
            generated_ids.append(tok_id)
            if tok_id == tokenizer.eos_token_id:
                break
    _sync_cuda(device)
    decode_ms = (time.perf_counter() - t_dec0) * 1000.0

    actual_decode_tokens = max(1, len(generated_ids) - 1)
    tpot_ms = decode_ms / float(actual_decode_tokens)
    throughput = 1000.0 / max(tpot_ms, 1e-6)
    preview = tokenizer.decode(generated_ids[:24], skip_special_tokens=True).replace("\n", " ")

    return LLMGenerationTiming(
        ttft_ms=prefill_ms + pre_hook_latency_ms,
        tpot_ms=tpot_ms,
        throughput_tok_s=throughput,
        sample_output_preview=preview,
    )


def _evaluate_qa_accuracy(
    model: Any,
    tokenizer: Any,
    qa_items: Sequence[MedicalQAItem],
    device: Any,
) -> float:
    """Compute exact multiple-choice clinical QA accuracy via first-token option logits."""
    import torch  # type: ignore

    if not qa_items:
        return 0.0
    choice_ids = resolve_choice_token_ids(tokenizer, qa_items[0].choice_labels)
    correct = 0
    with torch.no_grad():
        for item in qa_items:
            encoded = tokenizer(item.prompt, return_tensors="pt", truncation=True, max_length=768)
            input_ids = encoded["input_ids"].to(device)
            out = model(input_ids=input_ids, use_cache=False)
            last_logits = out.logits[0, -1, :].detach().float().cpu().numpy()
            pred_idx = score_qa_logits(last_logits, choice_ids)
            if pred_idx == item.gold_index:
                correct += 1
    return float(correct) / float(len(qa_items))


def _verify_fail_closed_llm_guards(
    card_template: SimulatedEV3CardState,
    envelope: Any,
    *,
    seed: int,
) -> None:
    """Assert Fail-Closed enforcement for NO_CARD, WRONG_KEY, ZERO_TOKEN, and ROLLBACK."""
    c1 = copy.deepcopy(card_template)
    c1.card_present = False
    fsm1 = DualModeTokenFSM(TraceDrivenEV3Simulator(c1, rng_seed=seed), envelope)
    try:
        fsm1.acquire_inference_key(b"llm_nocard_00001")
        raise AssertionError("Fail-Closed violation: NO_CARD not blocked.")
    except CardAbsentError:
        pass

    c2 = copy.deepcopy(card_template)
    fsm2 = DualModeTokenFSM(
        TraceDrivenEV3Simulator(c2, host_auth_key=b"\x00" * 16, rng_seed=seed), envelope
    )
    try:
        fsm2.acquire_inference_key(b"llm_wrongkey_001")
        raise AssertionError("Fail-Closed violation: WRONG_KEY not blocked.")
    except AuthenticationFailedError:
        pass

    c3 = copy.deepcopy(card_template)
    c3.value_balance = 0
    fsm3 = DualModeTokenFSM(TraceDrivenEV3Simulator(c3, rng_seed=seed), envelope)
    try:
        fsm3.acquire_inference_key(b"llm_zerotok_0001")
        raise AssertionError("Fail-Closed violation: ZERO_TOKEN not blocked.")
    except InsufficientBalanceError:
        pass

    c4 = copy.deepcopy(card_template)
    c4.value_balance = 50
    fsm4 = DualModeTokenFSM(
        TraceDrivenEV3Simulator(c4, rng_seed=seed),
        envelope,
        mode=MeteringMode.BATCH,
        batch_size=2,
        verify_card_continuity_on_batch_step=True,
    )
    with fsm4.authorize_inference(b"llm_rb_step_0001"):
        pass
    snap = fsm4.export_host_snapshot()
    with fsm4.authorize_inference(b"llm_rb_step_0002"):
        pass
    with fsm4.authorize_inference(b"llm_rb_step_0003"):
        pass
    fsm4.restore_host_snapshot(snap)
    try:
        fsm4.acquire_inference_key(b"llm_rb_after_001")
        raise AssertionError("Fail-Closed violation: ROLLBACK_ATTEMPT not blocked.")
    except RollbackDetectedError:
        pass


def evaluate_llm_b0_and_b1(
    *,
    runtime: LoadedLLMRuntime,
    model_name: str,
    dataset_name: str,
    qa_items: Sequence[MedicalQAItem],
    max_new_tokens: int = 64,
    probe_count: int = 10,
) -> tuple[BenchmarkRecord, BenchmarkRecord, float]:
    """Evaluate B0_Native and B1_DiskAES without reloading the 7B model."""
    _reset_vram_peak(runtime.device)
    acc = _evaluate_qa_accuracy(runtime.model, runtime.tokenizer, qa_items, runtime.device)

    probes = qa_items[: max(1, min(probe_count, len(qa_items)))]
    # Warmup once
    _measure_ttft_tpot_single_prompt(
        runtime.model, runtime.tokenizer, probes[0].prompt, runtime.device, max_new_tokens=16
    )

    timings = [
        _measure_ttft_tpot_single_prompt(
            runtime.model,
            runtime.tokenizer,
            item.prompt,
            runtime.device,
            max_new_tokens=max_new_tokens,
        )
        for item in probes
    ]
    avg_ttft = float(np.mean([t.ttft_ms for t in timings]))
    avg_tpot = float(np.mean([t.tpot_ms for t in timings]))
    avg_tps = float(np.mean([t.throughput_tok_s for t in timings]))
    baseline_vram_mb = _peak_vram_mb(runtime.device)

    b0 = BenchmarkRecord(
        track="track2_llm_lora",
        model=f"{model_name}_{runtime.precision}",
        dataset=dataset_name,
        masking_algo="none",
        layer_selection="none",
        baseline_mode=BaselineMode.B0_NATIVE.value,
        protect_ratio=0.0,
        batch_size=1,
        auth_state=AuthState.VALID.value,
        cold_start_s=round(runtime.cold_start_s, 4),
        latency_ms=None,
        ttft_ms=round(avg_ttft, 4),
        tpot_ms=round(avg_tpot, 4),
        throughput=round(avg_tps, 4),
        vram_overhead_mb=0.0,
        utility_metric=round(acc, 6),
    )

    aes_decrypt_s = measure_disk_aes_decryption_overhead_s(runtime.model)
    b1 = BenchmarkRecord(
        track="track2_llm_lora",
        model=f"{model_name}_{runtime.precision}",
        dataset=dataset_name,
        masking_algo="none",
        layer_selection="full_model",
        baseline_mode=BaselineMode.B1_DISK_AES.value,
        protect_ratio=100.0,
        batch_size=1,
        auth_state=AuthState.VALID.value,
        cold_start_s=round(runtime.cold_start_s + aes_decrypt_s, 4),
        latency_ms=None,
        ttft_ms=round(avg_ttft, 4),
        tpot_ms=round(avg_tpot, 4),
        throughput=round(avg_tps, 4),
        vram_overhead_mb=0.0,
        utility_metric=round(acc, 6),
    )
    return b0, b1, baseline_vram_mb


def _select_llm_specs(
    model: Any,
    *,
    layer_selection: str,
    protect_ratio: float,
    target_modules: Sequence[str],
) -> tuple[list[SelectedParameterSpec], dict[str, float]]:
    maskable = _filter_maskable_named_parameters(model)
    total_maskable = sum(int(p.numel()) for _, p in maskable)
    # Prevent a single giant tensor (e.g. 7.1% lm_head) from blowing past a 1%-5% budget
    max_single = (
        round(total_maskable * (protect_ratio / 100.0) * 0.6) if protect_ratio < 100.0 else None
    )
    scores = _compute_llm_priority_scores(
        maskable, target_modules, max_single_tensor_elements=max_single
    )

    if protect_ratio >= 100.0:
        specs = [
            SelectedParameterSpec(
                param_name=name,
                shape=tuple(param.shape),
                dtype=str(param.dtype).replace("torch.", ""),
                num_elements=int(param.numel()),
                sensitivity_score=scores[name],
                depth_bucket=DepthBucket.DEEP,
            )
            for name, param in maskable
        ]
        return specs, scores

    selector = (
        HeadOnlySelector()
        if layer_selection == "head_only"
        else SensitivityCrossLayerSelector(min_ndim=2)
    )
    return selector.select_parameters(maskable, protect_ratio, sensitivity_scores=scores), scores


def evaluate_llm_protected_config(
    *,
    runtime: LoadedLLMRuntime,
    model_name: str,
    dataset_name: str,
    qa_items: Sequence[MedicalQAItem],
    config: dict[str, Any],
    baseline_vram_mb: float,
    masking_algo: str,
    layer_selection: str,
    protect_ratio: float,
    batch_size: int,
    baseline_mode: str,
    max_new_tokens: int = 64,
    probe_count: int = 10,
    seed: int = 42,
    evaluate_unauthorized: bool = True,
) -> list[BenchmarkRecord]:
    """Evaluate Proposed (1%/3%/5%) or B2_FullMask (100%) with Zero-Copy GPU weight restoration."""
    import torch  # type: ignore

    target_modules = config.get("protection_targets", {}).get(
        "target_modules", ["q_proj", "k_proj", "v_proj", "o_proj", "lm_head", "lora_A", "lora_B"]
    )
    selected_specs, scores = _select_llm_specs(
        runtime.model,
        layer_selection=layer_selection,
        protect_ratio=protect_ratio,
        target_modules=target_modules,
    )
    backup = ParameterBackupGuard(runtime.model, [s.param_name for s in selected_specs])

    card = SimulatedEV3CardState.create_default(initial_balance=100_000, seed=seed)
    masker = get_masking_algorithm(masking_algo)
    selector = (
        HeadOnlySelector()
        if layer_selection == "head_only"
        else SensitivityCrossLayerSelector(min_ndim=2)
    )
    trace_summary = _load_trace_summary(config)

    try:
        _reset_vram_peak(runtime.device)
        t_seal0 = time.perf_counter()
        artifact = seal_pytorch_model(
            runtime.model,
            unlock_secret=card.unlock_secret,
            masker=masker,
            selector=selector,
            model_id=f"{model_name}-{dataset_name}",
            protect_ratio=protect_ratio,
            sensitivity_scores=scores,
            preselected_specs=selected_specs,
        )
        _sync_cuda(runtime.device)
        seal_cold_s = runtime.cold_start_s + (time.perf_counter() - t_seal0)
        print(
            f"    [Sealed {masking_algo}@{protect_ratio}%] actual_protected="
            f"{artifact.actual_protect_ratio_pct:.2f}% ({len(artifact.selected_specs)} tensors)"
        )

        metering_mode = MeteringMode.STRICT if batch_size == 1 else MeteringMode.BATCH
        sim = TraceDrivenEV3Simulator(
            card, trace_summary=trace_summary, inject_sleep=False, rng_seed=seed
        )
        fsm = DualModeTokenFSM(sim, artifact.envelope, mode=metering_mode, batch_size=batch_size)
        protected = PyTorchProtectedModel(runtime.model, artifact.selected_specs, masker, fsm)

        # 1. Valid authorization QA accuracy (unmasked once per batch chunk to match real serving)
        with protected.authorized_forward():
            valid_acc = _evaluate_qa_accuracy(
                runtime.model, runtime.tokenizer, qa_items, runtime.device
            )

        # 2. Measure per-request TTFT (including amortized EV3 hardware latency + unmask time) & TPOT
        probes = qa_items[: max(1, min(probe_count, len(qa_items)))]
        ttfts: list[float] = []
        tpots: list[float] = []
        throughputs: list[float] = []

        for item in probes:
            _sync_cuda(runtime.device)
            t_enter = time.perf_counter()
            with protected.authorized_forward():
                _sync_cuda(runtime.device)
                unmask_ms = (time.perf_counter() - t_enter) * 1000.0
                hw_ms = fsm.last_hardware_latency_ms
                timing = _measure_ttft_tpot_single_prompt(
                    runtime.model,
                    runtime.tokenizer,
                    item.prompt,
                    runtime.device,
                    max_new_tokens=max_new_tokens,
                    pre_hook_latency_ms=unmask_ms + hw_ms,
                )
            ttfts.append(timing.ttft_ms)
            tpots.append(timing.tpot_ms)
            throughputs.append(timing.throughput_tok_s)

        avg_ttft = float(np.mean(ttfts))
        avg_tpot = float(np.mean(tpots))
        avg_tps = float(np.mean(throughputs))
        vram_overhead = max(0.0, _peak_vram_mb(runtime.device) - baseline_vram_mb)

        records: list[BenchmarkRecord] = [
            BenchmarkRecord(
                track="track2_llm_lora",
                model=f"{model_name}_{runtime.precision}",
                dataset=dataset_name,
                masking_algo=masking_algo,
                layer_selection=layer_selection if protect_ratio < 100.0 else "full_model",
                baseline_mode=baseline_mode,
                protect_ratio=protect_ratio,
                batch_size=batch_size,
                auth_state=AuthState.VALID.value,
                cold_start_s=round(seal_cold_s, 4),
                latency_ms=None,
                ttft_ms=round(avg_ttft, 4),
                tpot_ms=round(avg_tpot, 4),
                throughput=round(avg_tps, 4),
                vram_overhead_mb=round(vram_overhead, 2),
                utility_metric=round(valid_acc, 6),
            )
        ]

        if evaluate_unauthorized:
            _verify_fail_closed_llm_guards(card, artifact.envelope, seed=seed)

            # Evaluate second-line collapse when attacker bypasses software guard and runs locked W'
            bypass_acc = _evaluate_qa_accuracy(
                runtime.model, runtime.tokenizer, qa_items, runtime.device
            )
            collapse_timing = _measure_ttft_tpot_single_prompt(
                runtime.model,
                runtime.tokenizer,
                probes[0].prompt,
                runtime.device,
                max_new_tokens=24,
            )
            print(
                f"    [Bypass Collapse Preview ({masking_algo}@{protect_ratio}%)] "
                f"acc={bypass_acc:.4f} | text={collapse_timing.sample_output_preview!r}"
            )

            for unauth_state in (
                AuthState.NO_CARD.value,
                AuthState.WRONG_KEY.value,
                AuthState.ZERO_TOKEN.value,
                AuthState.ROLLBACK_ATTEMPT.value,
            ):
                records.append(
                    BenchmarkRecord(
                        track="track2_llm_lora",
                        model=f"{model_name}_{runtime.precision}",
                        dataset=dataset_name,
                        masking_algo=masking_algo,
                        layer_selection=layer_selection if protect_ratio < 100.0 else "full_model",
                        baseline_mode=baseline_mode,
                        protect_ratio=protect_ratio,
                        batch_size=batch_size,
                        auth_state=unauth_state,
                        cold_start_s=round(seal_cold_s, 4),
                        latency_ms=None,
                        ttft_ms=round(collapse_timing.ttft_ms, 4),
                        tpot_ms=round(collapse_timing.tpot_ms, 4),
                        throughput=round(collapse_timing.throughput_tok_s, 4),
                        vram_overhead_mb=round(vram_overhead, 2),
                        utility_metric=round(bypass_acc, 6),
                    )
                )
        return records
    finally:
        backup.restore()
        gc.collect()
        if getattr(runtime.device, "type", str(runtime.device)) == "cuda":
            torch.cuda.empty_cache()
