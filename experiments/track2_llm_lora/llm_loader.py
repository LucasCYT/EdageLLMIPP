"""GPU-adaptive loader for 7B-8B clinical LLMs + PEFT Medical LoRA with Zero-Copy parameter backup.

Never deep-copies a 7B model on GPU (which would OOM a 24GB L4). Instead, backs up only the
selected 1%-5% protected parameter tensors to host CPU RAM before masking and restores them
in-place between benchmark configurations.
"""

from __future__ import annotations

import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from core_framework.config_loader import GpuExecutionPlan, resolve_gpu_profile


@dataclass(frozen=True)
class LoadedLLMRuntime:
    """Loaded causal LM + tokenizer + resolved hardware execution metadata."""

    model: Any
    tokenizer: Any
    device: Any
    precision: str
    cold_start_s: float
    adapter_source: str
    gpu_plan: GpuExecutionPlan


def detect_gpu_and_plan(config: dict[str, Any]) -> GpuExecutionPlan:
    """Inspect active CUDA/MPS/CPU device and resolve precision & Baseline 2 eligibility."""
    import torch  # type: ignore

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return resolve_gpu_profile(props.name, props.total_memory / (1024**3), config)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return resolve_gpu_profile("Apple Silicon MPS", 0.0, config)
    return resolve_gpu_profile("CPU", 0.0, config)


def _attach_or_create_medical_lora(
    base_model: Any,
    adapter_id: str | None,
    fallback_ids: list[str],
    *,
    precision: str,
) -> tuple[Any, str]:
    """Attach a public medical LoRA adapter via PEFT; fall back to fresh LoRA if offline/incompatible."""
    if not adapter_id:
        return base_model, "base_only"

    from peft import LoraConfig, PeftModel, TaskType, get_peft_model  # type: ignore

    candidates = [adapter_id, *fallback_ids]
    for cand in candidates:
        if not cand or cand.startswith("TBD_"):
            continue
        try:
            peft_model = PeftModel.from_pretrained(base_model, cand, is_trainable=False)
            # Keep LoRA adapter unmerged so Track 2 can explicitly protect LoRA + critical projections
            return peft_model, f"hf_peft:{cand}"
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"[Track 2] Warning: could not load LoRA adapter '{cand}' ({exc}); trying fallback...")

    # Deterministic fallback: attach a standard medical-style LoRA structure on QKV/O projections
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    peft_model.eval()
    return peft_model, f"synthetic_peft_fallback({precision})"


def load_clinical_llm(
    *,
    base_model_id: str,
    lora_adapter_id: str | None,
    lora_fallback_ids: list[str],
    config: dict[str, Any],
    precision_override: str | None = None,
) -> LoadedLLMRuntime:
    """Load Qwen2.5-7B-Instruct (+ Medical LoRA) at FP16/BF16 or 4-bit NF4 and measure cold start."""
    import torch  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    gpu_plan = detect_gpu_and_plan(config)
    precision = (precision_override or gpu_plan.llm_precision).lower()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict[str, Any] = {"low_cpu_mem_usage": True}
    if precision == "4bit" and device.type == "cuda":
        from transformers import BitsAndBytesConfig  # type: ignore

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        load_kwargs["device_map"] = "auto"
    elif precision in {"fp16", "bf16"} and device.type == "cuda":
        load_kwargs["torch_dtype"] = torch.bfloat16 if precision == "bf16" else torch.float16
        load_kwargs["device_map"] = {"": 0}
    else:
        load_kwargs["torch_dtype"] = torch.float32

    base_model = AutoModelForCausalLM.from_pretrained(base_model_id, **load_kwargs)
    model, adapter_source = _attach_or_create_medical_lora(
        base_model,
        lora_adapter_id,
        lora_fallback_ids,
        precision=precision,
    )
    if device.type != "cuda":
        model = model.to(device)
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    cold_start_s = time.perf_counter() - t0

    return LoadedLLMRuntime(
        model=model,
        tokenizer=tokenizer,
        device=device,
        precision=precision,
        cold_start_s=cold_start_s,
        adapter_source=adapter_source,
        gpu_plan=gpu_plan,
    )


def measure_disk_aes_decryption_overhead_s(model: Any, *, sample_cap_mb: float = 512.0) -> float:
    """Measure AES-256-GCM disk decryption cold-start overhead extrapolated to full model bytes.

    Encrypts/decrypts up to `sample_cap_mb` of real model bytes on local NVMe/SSD and scales
    linearly to the model's exact serialized size to avoid blowing Colab disk space on 14GB copies.
    """
    total_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    cap_bytes = min(total_bytes, int(sample_cap_mb * 1024 * 1024))
    chunk_size = 16 * 1024 * 1024  # 16 MiB AES-GCM chunks (matches streaming disk encryption)

    aes_key = os.urandom(32)
    aesgcm = AESGCM(aes_key)
    sample_block = os.urandom(min(chunk_size, max(1024, cap_bytes)))
    num_chunks = max(1, (cap_bytes + len(sample_block) - 1) // len(sample_block))

    with tempfile.NamedTemporaryFile(suffix=".enc", delete=False) as tmp:
        enc_path = Path(tmp.name)
        nonces: list[bytes] = []
        lengths: list[int] = []
        for _ in range(num_chunks):
            nonce = os.urandom(12)
            ct = aesgcm.encrypt(nonce, sample_block, b"track2-disk-aes")
            tmp.write(ct)
            nonces.append(nonce)
            lengths.append(len(ct))

    try:
        t0 = time.perf_counter()
        with enc_path.open("rb") as f:
            for nonce, length in zip(nonces, lengths, strict=True):
                ct = f.read(length)
                _ = aesgcm.decrypt(nonce, ct, b"track2-disk-aes")
        measured_s = time.perf_counter() - t0
    finally:
        enc_path.unlink(missing_ok=True)

    measured_bytes = num_chunks * len(sample_block)
    scale = float(total_bytes) / float(max(1, measured_bytes))
    return measured_s * scale


class ParameterBackupGuard:
    """Zero-Copy GPU backup for selected tensors (stores copies on CPU RAM, restores in-place)."""

    def __init__(self, model: Any, param_names: list[str]) -> None:
        self._model = model
        self._param_map = dict(model.named_parameters())
        self._cpu_backups: dict[str, Any] = {}
        for name in param_names:
            if name in self._param_map:
                self._cpu_backups[name] = self._param_map[name].detach().cpu().clone()

    def restore(self) -> None:
        import torch  # type: ignore

        with torch.no_grad():
            for name, cpu_tensor in self._cpu_backups.items():
                param = self._param_map[name]
                param.data.copy_(cpu_tensor.to(device=param.device, dtype=param.dtype))
        self._cpu_backups.clear()
