"""ResNet-50 / ViT-Base fine-tuning, evaluation metrics (AUROC/Acc), and Fisher/Taylor sensitivity."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EvalMetrics:
    """Clinical classification performance summary."""

    auroc: float
    accuracy: float
    num_samples: int


def create_vision_model(timm_id: str, num_classes: int, *, pretrained: bool = True) -> Any:
    """Instantiate ResNet-50 or ViT-Base via timm."""
    import timm  # type: ignore

    return timm.create_model(timm_id, pretrained=pretrained, num_classes=num_classes)


def compute_classification_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    num_classes: int,
) -> EvalMetrics:
    """Compute binary AUROC or multiclass Macro-AUROC (OvR) plus Top-1 accuracy safely."""
    from sklearn.metrics import roc_auc_score  # type: ignore

    shifted = logits - np.max(logits, axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs = probs / np.clip(np.sum(probs, axis=1, keepdims=True), 1e-12, None)

    preds = np.argmax(probs, axis=1)
    accuracy = float(np.mean(preds == labels))

    try:
        if num_classes == 2:
            auroc = float(roc_auc_score(labels, probs[:, 1]))
        else:
            auroc = float(
                roc_auc_score(
                    labels,
                    probs,
                    multi_class="ovr",
                    average="macro",
                    labels=list(range(num_classes)),
                )
            )
    except ValueError:
        # Degenerate single-class mini-batch fallback during tiny smoke tests
        auroc = 0.5

    return EvalMetrics(auroc=auroc, accuracy=accuracy, num_samples=len(labels))


def evaluate_model(
    model: Any,
    dataloader: Any,
    device: Any,
    *,
    num_classes: int,
    amp_fp16: bool = True,
) -> EvalMetrics:
    """Evaluate a PyTorch vision model and return AUROC + Accuracy."""
    import torch  # type: ignore

    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    use_amp = amp_fp16 and getattr(device, "type", str(device)) == "cuda"

    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(images)
            all_logits.append(out.detach().float().cpu().numpy())
            all_labels.append(targets.numpy())

    logits = np.concatenate(all_logits, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    return compute_classification_metrics(logits, labels, num_classes=num_classes)


def train_or_load_checkpoint(
    *,
    model_name: str,
    timm_id: str,
    dataset_name: str,
    num_classes: int,
    train_loader: Any,
    device: Any,
    checkpoint_dir: Path,
    epochs: int = 5,
    learning_rate: float = 3e-4,
    weight_decay: float = 1e-4,
    amp_fp16: bool = True,
    seed: int = 42,
    force_retrain: bool = False,
) -> tuple[Any, Path]:
    """Fine-tune ResNet-50 / ViT-Base once and cache checkpoint for all baseline evaluations."""
    import torch  # type: ignore
    from torch import nn  # type: ignore

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_dir / f"{model_name}_{dataset_name}_seed{seed}.pt"

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if ckpt_path.exists() and not force_retrain:
        model = create_vision_model(timm_id, num_classes=num_classes, pretrained=False)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        return model.to(device), ckpt_path

    model = create_vision_model(timm_id, num_classes=num_classes, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    use_amp = amp_fp16 and getattr(device, "type", str(device)) == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    model.train()
    for _ in range(epochs):
        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

    model.eval()
    torch.save(model.state_dict(), ckpt_path)
    return model, ckpt_path


def compute_parameter_sensitivity(
    model: Any,
    calibration_loader: Any,
    device: Any,
    *,
    max_batches: int = 16,
) -> dict[str, float]:
    """Estimate per-parameter importance via first-order Taylor / Fisher saliency |grad * weight|.

    Feeds directly into `SensitivityCrossLayerSelector` to pick the most critical 1%-5%
    parameters distributed across shallow, middle, and deep layers.
    """
    import torch  # type: ignore
    from torch import nn  # type: ignore

    was_training = model.training
    model.eval()
    criterion = nn.CrossEntropyLoss()
    accum: dict[str, float] = {name: 0.0 for name, _ in model.named_parameters()}
    steps = 0

    for batch_idx, (images, targets) in enumerate(calibration_loader):
        if batch_idx >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True, dtype=torch.long)
        model.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()

        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.grad is not None:
                    saliency = (param.grad.detach().float() * param.detach().float()).abs().mean()
                    accum[name] += float(saliency.item())
        steps += 1

    model.zero_grad(set_to_none=True)
    if was_training:
        model.train()

    if steps == 0:
        return accum
    return {name: val / float(steps) for name, val in accum.items()}
