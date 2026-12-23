"""Public Baseline 2: Sign-Flip + Channel/Row Permutation Masking (Bit-Exact Lossless).

Applies an orthogonal row/channel permutation along axis 0 combined with deterministic
sign-bit flipping derived from HKDF-SHA256(K_mask, param_id).

Operating on IEEE-754 sign bits (and MSB for int8) guarantees bit-exact lossless recovery
with zero floating-point rounding drift and zero NaN/Inf generation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from core_framework.masking_contract import MaskingAlgorithm, PluggableMasking

_ITEMSIZE_MAP = {
    "float16": 2,
    "fp16": 2,
    "half": 2,
    "bfloat16": 2,
    "bf16": 2,
    "float32": 4,
    "fp32": 4,
    "float": 4,
    "float64": 8,
    "int8": 1,
    "uint8": 1,
}


def _itemsize_for_dtype(dtype: str) -> int:
    norm = dtype.lower().replace("torch.", "")
    if norm not in _ITEMSIZE_MAP:
        raise ValueError(f"Unsupported dtype for PermSignMasking: {dtype}")
    return _ITEMSIZE_MAP[norm]


def _derive_perm_and_signs(
    mask_key: bytes,
    param_id: str,
    num_rows: int,
    num_elements: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive deterministic axis-0 permutation and per-element sign-flip mask (0x00 or 0x80)."""
    seed_bytes = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=None,
        info=f"edgellm-perm-sign:{param_id}".encode(),
    ).derive(bytes(mask_key))
    seed_words = np.frombuffer(seed_bytes, dtype=np.uint32)
    rng = np.random.default_rng(seed_words)

    perm = rng.permutation(num_rows) if num_rows > 1 else np.arange(num_rows, dtype=np.int64)
    flip_bits = rng.integers(0, 2, size=num_elements, dtype=np.uint8) * np.uint8(0x80)
    return perm, flip_bits


class PermSignMasking(PluggableMasking):
    """Bit-exact axis-0 channel/row permutation + IEEE-754 sign-bit flip masking."""

    @property
    def algorithm_name(self) -> str:
        return MaskingAlgorithm.PERM_SIGN.value

    @property
    def is_bit_exact(self) -> bool:
        return True

    def _apply_sign_flip_u8(
        self,
        raw_elems_u8: np.ndarray,
        flip_bits: np.ndarray,
        itemsize: int,
    ) -> np.ndarray:
        """Flip the MSB (sign bit in little-endian IEEE-754 and int8) of each element."""
        out = raw_elems_u8.copy()
        flat_view = out.reshape(-1, itemsize)
        flat_view[:, itemsize - 1] ^= flip_bits
        return out

    def mask_bytes(
        self,
        raw_weight_bytes: bytes,
        mask_key: bytes,
        param_id: str,
        dtype: str,
        shape: tuple[int, ...],
    ) -> bytes:
        if not shape:
            return raw_weight_bytes
        itemsize = _itemsize_for_dtype(dtype)
        num_rows = shape[0]
        num_elements = int(np.prod(shape))
        row_elems = num_elements // num_rows

        perm, flip_bits = _derive_perm_and_signs(mask_key, param_id, num_rows, num_elements)
        arr = np.frombuffer(raw_weight_bytes, dtype=np.uint8).reshape(num_rows, row_elems, itemsize)
        # Step 1: flip sign bits, Step 2: permute rows/channels along axis 0
        flipped = self._apply_sign_flip_u8(arr, flip_bits, itemsize)
        permuted = flipped[perm]
        return np.ascontiguousarray(permuted).tobytes()

    def unmask_bytes(
        self,
        masked_weight_bytes: bytes,
        mask_key: bytes,
        param_id: str,
        dtype: str,
        shape: tuple[int, ...],
    ) -> bytes:
        if not shape:
            return masked_weight_bytes
        itemsize = _itemsize_for_dtype(dtype)
        num_rows = shape[0]
        num_elements = int(np.prod(shape))
        row_elems = num_elements // num_rows

        perm, flip_bits = _derive_perm_and_signs(mask_key, param_id, num_rows, num_elements)
        inv_perm = np.argsort(perm)

        arr = np.frombuffer(masked_weight_bytes, dtype=np.uint8).reshape(
            num_rows, row_elems, itemsize
        )
        # Exact inverse: Step 1: inverse permute, Step 2: flip same sign bits back
        unpermuted = arr[inv_perm]
        restored = self._apply_sign_flip_u8(unpermuted, flip_bits, itemsize)
        return np.ascontiguousarray(restored).tobytes()

    def _transform_tensor(
        self,
        tensor: Any,
        mask_key: bytes,
        param_id: str,
        *,
        inverse: bool,
    ) -> Any:
        if isinstance(tensor, np.ndarray):
            contiguous = np.ascontiguousarray(tensor)
            dtype_str = str(contiguous.dtype)
            fn = self.unmask_bytes if inverse else self.mask_bytes
            out_bytes = fn(contiguous.tobytes(), mask_key, param_id, dtype_str, contiguous.shape)
            return np.frombuffer(out_bytes, dtype=contiguous.dtype).reshape(contiguous.shape).copy()

        try:
            import torch  # type: ignore
        except ImportError as exc:
            raise TypeError(f"Unsupported tensor type: {type(tensor)!r}") from exc

        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Unsupported tensor type: {type(tensor)!r}")
        if tensor.ndim == 0:
            return tensor.clone()

        orig_device = tensor.device
        orig_dtype = tensor.dtype
        shape = tuple(tensor.shape)
        dtype_str = str(orig_dtype).replace("torch.", "")
        itemsize = _itemsize_for_dtype(dtype_str)
        num_rows = shape[0]
        num_elements = tensor.numel()
        row_elems = num_elements // num_rows

        perm, flip_bits = _derive_perm_and_signs(mask_key, param_id, num_rows, num_elements)
        perm_t = torch.from_numpy(np.argsort(perm) if inverse else perm).to(
            device=orig_device, dtype=torch.long
        )
        flip_t = torch.from_numpy(flip_bits).to(device=orig_device).reshape(num_rows, row_elems)

        u8 = tensor.detach().contiguous().view(torch.uint8).reshape(num_rows, row_elems, itemsize)
        if not inverse:
            out = u8.clone()
            out[:, :, itemsize - 1] ^= flip_t
            out = out.index_select(0, perm_t)
        else:
            out = u8.index_select(0, perm_t).clone()
            out[:, :, itemsize - 1] ^= flip_t

        return out.contiguous().view(orig_dtype).reshape(shape)

    def mask_tensor(self, tensor: Any, mask_key: bytes, param_id: str) -> Any:
        return self._transform_tensor(tensor, mask_key, param_id, inverse=False)

    def unmask_tensor(self, tensor: Any, mask_key: bytes, param_id: str) -> Any:
        return self._transform_tensor(tensor, mask_key, param_id, inverse=True)
