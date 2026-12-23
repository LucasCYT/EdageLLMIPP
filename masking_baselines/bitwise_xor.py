"""Public Baseline 1: Bitwise XOR Stream Masking (Bit-Exact Lossless for FP16/BF16/FP32/INT8).

Derives a per-parameter AES-256-CTR keystream via HKDF-SHA256(K_mask, param_id) and applies
vectorized XOR directly on the raw byte representation of weights.

When `preserve_finite_exponent=True` (default), high exponent bits of IEEE-754 floats are
preserved so masked weights remain finite (preventing NaN crashes during unauthorized AUROC
evaluation) while randomizing the sign bit, low exponent bits, and full mantissa. Because XOR
is self-inverse, unmasking reproduces the original tensor bit-for-bit with 0.0 drift.
"""

from __future__ import annotations

import struct
from typing import Any

import numpy as np
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from core_framework.masking_contract import MaskingAlgorithm, PluggableMasking


def _derive_ctr_keystream(mask_key: bytes, param_id: str, nbytes: int) -> np.ndarray:
    """Generate a deterministic, cryptographically strong keystream of length `nbytes`."""
    if nbytes == 0:
        return np.empty(0, dtype=np.uint8)
    material = HKDF(
        algorithm=hashes.SHA256(),
        length=48,  # 32-byte AES-256 key + 16-byte CTR nonce
        salt=None,
        info=f"edgellm-xor-stream:{param_id}".encode(),
    ).derive(bytes(mask_key))
    aes_key, ctr_nonce = material[:32], material[32:48]
    cipher = Cipher(algorithms.AES(aes_key), modes.CTR(ctr_nonce))
    encryptor = cipher.encryptor()
    stream = encryptor.update(b"\x00" * nbytes) + encryptor.finalize()
    return np.frombuffer(stream, dtype=np.uint8).copy()


def _apply_finite_safe_mask(stream: np.ndarray, dtype: str) -> None:
    """Constrain keystream in-place so IEEE-754 float XOR never emits NaN/Inf.

    Assumes little-endian storage (x86_64 / arm64).
    - float16: preserve E4..E2 (0x70 on byte 1); XOR sign + E1..E0 + all 10 mantissa bits.
    - bfloat16: preserve E7..E1 (0x7F on byte 1); XOR sign + E0 + all 7 mantissa bits.
    - float32: preserve E7..E1 (0x7F on byte 3); XOR sign + E0 + all 23 mantissa bits.
    """
    norm = dtype.lower().replace("torch.", "")
    if norm in {"float16", "fp16", "half"}:
        view = stream.reshape(-1, 2)
        view[:, 1] &= np.uint8(0x8F)
    elif norm in {"bfloat16", "bf16"}:
        view = stream.reshape(-1, 2)
        view[:, 1] &= np.uint8(0x80)
    elif norm in {"float32", "fp32", "float"}:
        view = stream.reshape(-1, 4)
        view[:, 3] &= np.uint8(0x80)


def _normalize_dtype_str(obj: Any) -> str:
    return str(obj).replace("torch.", "")


class BitwiseXorMasking(PluggableMasking):
    """Bit-exact AES-256-CTR bitwise XOR weight masking."""

    def __init__(self, *, preserve_finite_exponent: bool = True) -> None:
        self._preserve_finite_exponent = preserve_finite_exponent

    @property
    def algorithm_name(self) -> str:
        return MaskingAlgorithm.BITWISE_XOR.value

    @property
    def is_bit_exact(self) -> bool:
        return True

    def _transform_bytes(
        self,
        weight_bytes: bytes,
        mask_key: bytes,
        param_id: str,
        dtype: str,
    ) -> bytes:
        raw = np.frombuffer(weight_bytes, dtype=np.uint8)
        stream = _derive_ctr_keystream(mask_key, param_id, raw.size)
        if self._preserve_finite_exponent:
            _apply_finite_safe_mask(stream, dtype)
        return np.bitwise_xor(raw, stream).tobytes()

    def mask_bytes(
        self,
        raw_weight_bytes: bytes,
        mask_key: bytes,
        param_id: str,
        dtype: str,
        shape: tuple[int, ...],
    ) -> bytes:
        del shape
        return self._transform_bytes(raw_weight_bytes, mask_key, param_id, dtype)

    def unmask_bytes(
        self,
        masked_weight_bytes: bytes,
        mask_key: bytes,
        param_id: str,
        dtype: str,
        shape: tuple[int, ...],
    ) -> bytes:
        del shape
        # XOR is strictly self-inverse
        return self._transform_bytes(masked_weight_bytes, mask_key, param_id, dtype)

    def _transform_tensor(self, tensor: Any, mask_key: bytes, param_id: str) -> Any:
        if isinstance(tensor, np.ndarray):
            dtype_str = _normalize_dtype_str(tensor.dtype)
            contiguous = np.ascontiguousarray(tensor)
            out_bytes = self._transform_bytes(
                contiguous.tobytes(), mask_key, param_id, dtype_str
            )
            return np.frombuffer(out_bytes, dtype=contiguous.dtype).reshape(contiguous.shape).copy()

        # PyTorch Tensor path (lazy import to keep core lightweight without torch)
        try:
            import torch  # type: ignore
        except ImportError as exc:
            raise TypeError(f"Unsupported tensor type: {type(tensor)!r}") from exc

        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Unsupported tensor type: {type(tensor)!r}")

        dtype_str = _normalize_dtype_str(tensor.dtype)
        orig_device = tensor.device
        orig_dtype = tensor.dtype
        orig_shape = tuple(tensor.shape)

        flat_u8 = tensor.detach().contiguous().view(torch.uint8).reshape(-1)
        stream_np = _derive_ctr_keystream(mask_key, param_id, flat_u8.numel())
        if self._preserve_finite_exponent:
            _apply_finite_safe_mask(stream_np, dtype_str)
        stream_t = torch.from_numpy(stream_np).to(device=orig_device)
        out_u8 = torch.bitwise_xor(flat_u8, stream_t)
        return out_u8.view(orig_dtype).reshape(orig_shape).clone()

    def mask_tensor(self, tensor: Any, mask_key: bytes, param_id: str) -> Any:
        return self._transform_tensor(tensor, mask_key, param_id)

    def unmask_tensor(self, tensor: Any, mask_key: bytes, param_id: str) -> Any:
        return self._transform_tensor(tensor, mask_key, param_id)


def format_fp16_bit_pattern(value: float) -> int:
    """Debug utility returning the IEEE-754 uint16 bit pattern of an FP16 scalar."""
    return struct.unpack("<H", np.float16(value).tobytes())[0]
