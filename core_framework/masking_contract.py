"""Crypto-agile pluggable weight masking and sensitivity-guided layer selection contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any


class MaskingAlgorithm(str, Enum):
    """Public lossless baseline masking algorithms (private variants live in private_adapters/)."""

    BITWISE_XOR = "xor"
    PERM_SIGN = "perm_sign"


class LayerSelectionMode(str, Enum):
    """Weight selection strategies compared in recovery-attack evaluations."""

    HEAD_ONLY = "head_only"
    SENSITIVITY_CROSS_LAYER = "sensitivity_cross_layer"


class DepthBucket(str, Enum):
    """Coarse network depth partition for cross-layer sensitivity distribution."""

    SHALLOW = "shallow"
    MIDDLE = "middle"
    DEEP = "deep"


@dataclass(frozen=True)
class MaskingKeyEnvelope:
    """Serialized key envelope unwrapped using the card's key-gated unlock secret."""

    model_id: str
    algorithm: str
    protect_ratio: float
    layer_selection: str
    wrapped_mask_key: bytes
    key_salt: bytes
    envelope_version: str = "1.0"


@dataclass(frozen=True)
class SelectedParameterSpec:
    """Metadata describing a parameter tensor selected for selective protection (1%-5%)."""

    param_name: str
    shape: tuple[int, ...]
    dtype: str
    num_elements: int
    sensitivity_score: float
    depth_bucket: DepthBucket


class PluggableMasking(ABC):
    """Abstract T(W, K_mask) contract decoupling hardware authorization from math obfuscation.

    Public baselines must guarantee bit-exact lossless recovery (0% utility drop under valid auth)
    for FP16/BF16/INT8 tensors while collapsing unauthorized inference to random-guess accuracy.
    """

    @property
    @abstractmethod
    def algorithm_name(self) -> str:
        """Short canonical algorithm tag logged in Benchmark CSV."""

    @property
    @abstractmethod
    def is_bit_exact(self) -> bool:
        """Whether unmask(mask(W, K), K) reproduces W bit-for-bit without rounding drift."""

    @abstractmethod
    def mask_bytes(
        self,
        raw_weight_bytes: bytes,
        mask_key: bytes,
        param_id: str,
        dtype: str,
        shape: tuple[int, ...],
    ) -> bytes:
        """Transform raw tensor bytes into masked representation W' = T(W, K_mask)."""

    @abstractmethod
    def unmask_bytes(
        self,
        masked_weight_bytes: bytes,
        mask_key: bytes,
        param_id: str,
        dtype: str,
        shape: tuple[int, ...],
    ) -> bytes:
        """Recover original tensor bytes W = T^{-1}(W', K_mask)."""

    @abstractmethod
    def mask_tensor(self, tensor: Any, mask_key: bytes, param_id: str) -> Any:
        """Framework-level tensor masking helper (e.g., PyTorch Tensor)."""

    @abstractmethod
    def unmask_tensor(self, tensor: Any, mask_key: bytes, param_id: str) -> Any:
        """Framework-level tensor unmasking helper for in-memory forward-pass hooks."""


class LayerSelector(ABC):
    """Contract for selecting the 1%-5% critical parameters to protect."""

    @property
    @abstractmethod
    def selection_mode(self) -> LayerSelectionMode:
        """Canonical selection mode tag."""

    @abstractmethod
    def select_parameters(
        self,
        named_parameters: Any,
        protect_ratio: float,
        **kwargs: Any,
    ) -> list[SelectedParameterSpec]:
        """Return ordered critical parameter specs meeting the target protect_ratio."""
