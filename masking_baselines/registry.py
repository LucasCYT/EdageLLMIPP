"""Crypto-agile registry for public baseline masking algorithms and optional private adapters."""

from __future__ import annotations

from collections.abc import Callable

from core_framework.masking_contract import MaskingAlgorithm, PluggableMasking
from masking_baselines.bitwise_xor import BitwiseXorMasking
from masking_baselines.perm_sign import PermSignMasking

_REGISTRY: dict[str, Callable[..., PluggableMasking]] = {
    MaskingAlgorithm.BITWISE_XOR.value: BitwiseXorMasking,
    MaskingAlgorithm.PERM_SIGN.value: PermSignMasking,
}


def register_masking_algorithm(name: str, factory: Callable[..., PluggableMasking]) -> None:
    """Register an additional PluggableMasking implementation (e.g., from private_adapters)."""
    _REGISTRY[name] = factory


def get_masking_algorithm(name: str, **kwargs: object) -> PluggableMasking:
    """Instantiate a registered PluggableMasking algorithm by canonical name."""
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY))
        raise KeyError(f"Unknown masking algorithm '{name}'. Available: {available}")
    return _REGISTRY[name](**kwargs)


def list_masking_algorithms() -> list[str]:
    """Return all currently registered masking algorithm identifiers."""
    return sorted(_REGISTRY)
