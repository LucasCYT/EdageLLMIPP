"""Fine-tuning Recovery Attack evaluation (Figure 5: Head-Only vs. Sensitivity Cross-Layer).

Models a strong white-box adversary who steals the locked model checkpoint (95%-99% plaintext
backbone + 1%-5% masked parameters), re-initializes the corrupted masked tensors, and fine-tunes
the entire model using 1%, 5%, or 10% labeled clinical training data.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Mapping
from typing import Any

from core_framework import (
    AuthState,
    BaselineMode,
    BenchmarkRecord,
    HeadOnlySelector,
    SensitivityCrossLayerSelector,
    SimulatedEV3CardState,
    seal_pytorch_model,
)
from experiments.track1_medimg.data_loaders import sample_stratified_subset
from experiments.track1_medimg.trainer import evaluate_model
from masking_baselines import get_masking_algorithm


def _reinit_masked_parameters(model: Any, protected_names: set[str], seed: int) -> None:
    """Adversary resets detected/corrupted masked tensors using standard PyTorch init rules.

    Note: 1D normalization scales (BatchNorm/LayerNorm `.weight`) must be reset to 1.0,
    not 0.0, otherwise gradients through residual/head normalization collapse to zero.
    """
    import torch  # type: ignore
    from torch import nn  # type: ignore

    torch.manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name not in protected_names:
                continue
            lname = name.lower()
            if param.ndim >= 2:
                nn.init.kaiming_normal_(param, nonlinearity="relu")
            elif lname.endswith(".weight") and any(k in lname for k in ("bn", "norm", "downsample.1")):
                nn.init.ones_(param)
            else:
                nn.init.zeros_(param)


def run_recovery_attack_matrix(
    *,
    base_model: Any,
    model_name: str,
    dataset_name: str,
    num_classes: int,
    train_dataset: Any,
    eval_loader: Any,
    device: Any,
    sensitivity_scores: Mapping[str, float],
    masking_algo: str = "xor",
    compare_selections: list[str] | None = None,
    protect_ratios: list[float] | None = None,
    ft_budget_pcts: list[float] | None = None,
    epochs: int = 10,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    amp_fp16: bool = True,
    seed: int = 42,
) -> list[BenchmarkRecord]:
    """Execute full recovery-attack grid comparing head_only vs. sensitivity_cross_layer."""
    import torch  # type: ignore
    from torch import nn  # type: ignore
    from torch.utils.data import DataLoader  # type: ignore

    selections = compare_selections or ["head_only", "sensitivity_cross_layer"]
    ratios = protect_ratios or [1.0, 3.0, 5.0]
    budgets = ft_budget_pcts or [1.0, 5.0, 10.0]

    masker = get_masking_algorithm(masking_algo)
    card = SimulatedEV3CardState.create_default(initial_balance=100, seed=seed)
    use_amp = amp_fp16 and getattr(device, "type", str(device)) == "cuda"
    records: list[BenchmarkRecord] = []

    for sel_mode in selections:
        selector = (
            HeadOnlySelector()
            if sel_mode == "head_only"
            else SensitivityCrossLayerSelector()
        )
        for ratio in ratios:
            # Seal once per (selection, ratio) to determine exact locked parameters
            sealed_template = copy.deepcopy(base_model).to("cpu")
            artifact = seal_pytorch_model(
                sealed_template,
                unlock_secret=card.unlock_secret,
                masker=masker,
                selector=selector,
                model_id=f"{model_name}-{dataset_name}-recovery",
                protect_ratio=ratio,
                sensitivity_scores=sensitivity_scores,
            )
            protected_names = {s.param_name for s in artifact.selected_specs}

            for budget_pct in budgets:
                subset = sample_stratified_subset(train_dataset, budget_pct, seed=seed)
                ft_loader = DataLoader(
                    subset,
                    batch_size=min(batch_size, max(1, len(subset))),
                    shuffle=True,
                    num_workers=0,
                )

                attacked = copy.deepcopy(sealed_template).to(device)
                _reinit_masked_parameters(attacked, protected_names, seed=seed + int(budget_pct))

                optimizer = torch.optim.AdamW(attacked.parameters(), lr=learning_rate)
                criterion = nn.CrossEntropyLoss()
                scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

                t0 = time.perf_counter()
                attacked.train()
                for _ in range(epochs):
                    for images, targets in ft_loader:
                        images = images.to(device, non_blocking=True)
                        targets = targets.to(device, non_blocking=True, dtype=torch.long)
                        optimizer.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", enabled=use_amp):
                            logits = attacked(images)
                            loss = criterion(logits, targets)
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()

                recovered = evaluate_model(
                    attacked, eval_loader, device, num_classes=num_classes, amp_fp16=amp_fp16
                )
                elapsed_s = time.perf_counter() - t0

                records.append(
                    BenchmarkRecord(
                        track="track1_medimg",
                        model=model_name,
                        dataset=dataset_name,
                        masking_algo=masking_algo,
                        layer_selection=sel_mode,
                        baseline_mode=BaselineMode.PROPOSED.value,
                        protect_ratio=float(ratio),
                        batch_size=1,
                        auth_state=AuthState.NO_CARD.value,
                        cold_start_s=round(elapsed_s, 4),
                        latency_ms=None,
                        ttft_ms=None,
                        tpot_ms=None,
                        throughput=0.0,
                        vram_overhead_mb=0.0,
                        utility_metric=round(recovered.auroc, 6),
                        recovery_ft_budget_pct=float(budget_pct),
                    )
                )

    return records
