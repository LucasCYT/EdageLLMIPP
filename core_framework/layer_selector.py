"""Parameter selection strategies: Head-Only control vs. Sensitivity-Guided Cross-Layer.

Both selectors accept either:
- an iterable of `(name, tensor)` pairs (e.g., `model.named_parameters()` or dict `.items()`),
  where `tensor` is a NumPy ndarray or PyTorch Tensor.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from core_framework.masking_contract import (
    DepthBucket,
    LayerSelectionMode,
    LayerSelector,
    SelectedParameterSpec,
)

_HEAD_KEYWORDS = ("head", "fc", "classifier", "lm_head", "score", "out_proj")


def _extract_param_meta(name: str, tensor: Any) -> tuple[tuple[int, ...], str, int, float]:
    """Return (shape, dtype_str, num_elements, default_l2_importance) for NumPy or PyTorch."""
    if isinstance(tensor, np.ndarray):
        shape = tuple(tensor.shape)
        dtype_str = str(tensor.dtype)
        numel = int(tensor.size)
        arr_f32 = tensor.astype(np.float32, copy=False)
        score = float(np.sqrt(np.mean(arr_f32 * arr_f32))) if numel > 0 else 0.0
        return shape, dtype_str, numel, score

    try:
        import torch  # type: ignore
    except ImportError as exc:
        raise TypeError(f"Unsupported parameter tensor for '{name}': {type(tensor)!r}") from exc

    if isinstance(tensor, torch.Tensor):
        shape = tuple(tensor.shape)
        dtype_str = str(tensor.dtype).replace("torch.", "")
        numel = int(tensor.numel())
        with torch.no_grad():
            score = float(tensor.detach().float().pow(2).mean().sqrt().item()) if numel > 0 else 0.0
        return shape, dtype_str, numel, score

    raise TypeError(f"Unsupported parameter tensor for '{name}': {type(tensor)!r}")


def _assign_depth_bucket(index: int, total_count: int) -> DepthBucket:
    if total_count <= 1:
        return DepthBucket.DEEP
    frac = index / float(total_count)
    if frac < 1.0 / 3.0:
        return DepthBucket.SHALLOW
    if frac < 2.0 / 3.0:
        return DepthBucket.MIDDLE
    return DepthBucket.DEEP


class HeadOnlySelector(LayerSelector):
    """Control baseline: selects parameters exclusively from the deepest/head layers."""

    def __init__(self, *, min_ndim: int = 2) -> None:
        self._min_ndim = min_ndim

    @property
    def selection_mode(self) -> LayerSelectionMode:
        return LayerSelectionMode.HEAD_ONLY

    def select_parameters(
        self,
        named_parameters: Iterable[tuple[str, Any]],
        protect_ratio: float,
        **kwargs: Any,
    ) -> list[SelectedParameterSpec]:
        del kwargs
        if not (0.0 <= protect_ratio <= 100.0):
            raise ValueError(f"protect_ratio must be in [0, 100], got {protect_ratio}")
        params = list(named_parameters)
        if not params or protect_ratio == 0.0:
            return []

        metas: list[tuple[int, str, tuple[int, ...], str, int, float]] = []
        eligible: list[tuple[int, str, tuple[int, ...], str, int, float]] = []
        total_elements = 0
        for idx, (name, tensor) in enumerate(params):
            shape, dtype_str, numel, l2_score = _extract_param_meta(name, tensor)
            if numel == 0:
                continue
            item = (idx, name, shape, dtype_str, numel, l2_score)
            metas.append(item)
            if len(shape) >= self._min_ndim:
                eligible.append(item)
            total_elements += numel

        if total_elements == 0:
            return []
        if protect_ratio >= 100.0:
            return [
                SelectedParameterSpec(
                    param_name=name,
                    shape=shape,
                    dtype=dtype_str,
                    num_elements=numel,
                    sensitivity_score=score,
                    depth_bucket=_assign_depth_bucket(idx, len(params)),
                )
                for idx, name, shape, dtype_str, numel, score in metas
            ]

        pool = eligible if eligible else metas
        target_elements = max(1, round(total_elements * (protect_ratio / 100.0)))

        # Prioritize explicit head-named parameters first, then deepest parameters in reverse order
        def _head_priority(item: tuple[int, str, tuple[int, ...], str, int, float]) -> tuple[int, int]:
            idx, name = item[0], item[1].lower()
            is_head = 1 if any(kw in name for kw in _HEAD_KEYWORDS) else 0
            return (is_head, idx)

        ordered = sorted(pool, key=_head_priority, reverse=True)
        selected: list[SelectedParameterSpec] = []
        accumulated = 0
        for idx, name, shape, dtype_str, numel, score in ordered:
            if accumulated >= target_elements and selected:
                break
            if accumulated + numel > target_elements * 1.35 and selected:
                continue
            selected.append(
                SelectedParameterSpec(
                    param_name=name,
                    shape=shape,
                    dtype=dtype_str,
                    num_elements=numel,
                    sensitivity_score=score,
                    depth_bucket=_assign_depth_bucket(idx, len(params)),
                )
            )
            accumulated += numel

        return selected


class SensitivityCrossLayerSelector(LayerSelector):
    """Proposed strategy: distributes 1%-5% protection across shallow, middle, and deep layers.

    Uses externally supplied Fisher-information / gradient-norm sensitivity scores when
    available (falling back to parameter RMS magnitude), enforcing per-bucket quotas so
    intermediate feature representations collapse and resist fine-tuning recovery attacks.
    """

    def __init__(
        self,
        *,
        bucket_weights: Mapping[DepthBucket, float] | None = None,
        min_ndim: int = 2,
    ) -> None:
        weights = dict(
            bucket_weights
            if bucket_weights is not None
            else {
                DepthBucket.SHALLOW: 0.25,
                DepthBucket.MIDDLE: 0.40,
                DepthBucket.DEEP: 0.35,
            }
        )
        total_w = sum(weights.values())
        if total_w <= 0:
            raise ValueError("bucket_weights must sum to a positive number.")
        self._bucket_weights = {k: v / total_w for k, v in weights.items()}
        self._min_ndim = min_ndim

    @property
    def selection_mode(self) -> LayerSelectionMode:
        return LayerSelectionMode.SENSITIVITY_CROSS_LAYER

    def select_parameters(
        self,
        named_parameters: Iterable[tuple[str, Any]],
        protect_ratio: float,
        *,
        sensitivity_scores: Mapping[str, float] | None = None,
        **kwargs: Any,
    ) -> list[SelectedParameterSpec]:
        del kwargs
        if not (0.0 <= protect_ratio <= 100.0):
            raise ValueError(f"protect_ratio must be in [0, 100], got {protect_ratio}")
        params = list(named_parameters)
        if not params or protect_ratio == 0.0:
            return []

        all_specs: list[SelectedParameterSpec] = []
        eligible_by_bucket: dict[DepthBucket, list[SelectedParameterSpec]] = {
            DepthBucket.SHALLOW: [],
            DepthBucket.MIDDLE: [],
            DepthBucket.DEEP: [],
        }
        total_elements = 0

        for idx, (name, tensor) in enumerate(params):
            shape, dtype_str, numel, default_score = _extract_param_meta(name, tensor)
            if numel == 0:
                continue
            total_elements += numel
            score = (
                float(sensitivity_scores[name])
                if sensitivity_scores is not None and name in sensitivity_scores
                else default_score
            )
            bucket = _assign_depth_bucket(idx, len(params))
            spec = SelectedParameterSpec(
                param_name=name,
                shape=shape,
                dtype=dtype_str,
                num_elements=numel,
                sensitivity_score=score,
                depth_bucket=bucket,
            )
            all_specs.append(spec)
            if len(shape) >= self._min_ndim:
                eligible_by_bucket[bucket].append(spec)

        if total_elements == 0:
            return []
        if protect_ratio >= 100.0:
            return all_specs

        # Fall back to all parameters if a tiny toy model has no tensors with ndim >= min_ndim
        if not any(eligible_by_bucket.values()):
            for spec in all_specs:
                eligible_by_bucket[spec.depth_bucket].append(spec)

        target_elements = max(1, round(total_elements * (protect_ratio / 100.0)))
        selected: list[SelectedParameterSpec] = []
        selected_names: set[str] = set()
        accumulated = 0

        # Pass 1: satisfy per-depth-bucket quotas by descending sensitivity score
        for bucket in (DepthBucket.SHALLOW, DepthBucket.MIDDLE, DepthBucket.DEEP):
            bucket_quota = max(1, round(target_elements * self._bucket_weights[bucket]))
            candidates = sorted(
                eligible_by_bucket[bucket],
                key=lambda s: s.sensitivity_score,
                reverse=True,
            )
            bucket_acc = 0
            for spec in candidates:
                if bucket_acc >= bucket_quota:
                    break
                if bucket_acc > 0 and (bucket_acc + spec.num_elements) > bucket_quota * 1.4:
                    continue
                selected.append(spec)
                selected_names.add(spec.param_name)
                bucket_acc += spec.num_elements
                accumulated += spec.num_elements

        # Pass 2: top up globally if buckets under-filled the requested protect_ratio
        if accumulated < target_elements * 0.85:
            remaining = [
                spec
                for bucket_specs in eligible_by_bucket.values()
                for spec in bucket_specs
                if spec.param_name not in selected_names
            ]
            remaining.sort(key=lambda s: s.sensitivity_score, reverse=True)
            for spec in remaining:
                if accumulated >= target_elements:
                    break
                if accumulated + spec.num_elements > target_elements * 1.25 and selected:
                    continue
                selected.append(spec)
                selected_names.add(spec.param_name)
                accumulated += spec.num_elements

        return selected
