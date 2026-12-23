"""Public lossless baseline masking algorithms (Bitwise XOR & Sign-Flip + Permutation)."""

from masking_baselines.bitwise_xor import BitwiseXorMasking
from masking_baselines.perm_sign import PermSignMasking
from masking_baselines.registry import (
    get_masking_algorithm,
    list_masking_algorithms,
    register_masking_algorithm,
)

__all__ = [
    "BitwiseXorMasking",
    "PermSignMasking",
    "get_masking_algorithm",
    "list_masking_algorithms",
    "register_masking_algorithm",
]
