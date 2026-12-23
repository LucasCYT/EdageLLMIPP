"""Layer 1 Key Custody: AES-256-GCM + HKDF-SHA256 Key Envelope bound to model metadata.

Unwrapping requires the key-gated 32-byte unlock secret released by the hardware anchor
after AuthenticateEV2First + Debit/CommitTransaction. Tampering with model_id, algorithm,
protect_ratio, layer_selection, or providing the wrong card secret triggers Fail-Closed
AuthenticationFailedError.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from core_framework.hardware_anchor import AuthenticationFailedError, secure_zeroize
from core_framework.masking_contract import MaskingKeyEnvelope

_NONCE_LEN = 12
_SALT_LEN = 16
_KEK_LEN = 32


def _build_aad(
    model_id: str,
    algorithm: str,
    protect_ratio: float,
    layer_selection: str,
    envelope_version: str,
) -> bytes:
    canonical = (
        f"v={envelope_version}|model={model_id}|algo={algorithm}"
        f"|ratio={protect_ratio:.4f}|sel={layer_selection}"
    )
    return canonical.encode("utf-8")


def _derive_kek(unlock_secret: bytes | bytearray, salt: bytes, model_id: str) -> bytearray:
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=_KEK_LEN,
        salt=salt,
        info=f"edgellm-ip-envelope-kek:{model_id}".encode(),
    )
    return bytearray(hkdf.derive(bytes(unlock_secret)))


def wrap_mask_key(
    mask_key: bytes | bytearray,
    unlock_secret: bytes | bytearray,
    *,
    model_id: str,
    algorithm: str,
    protect_ratio: float,
    layer_selection: str,
    envelope_version: str = "1.0",
) -> MaskingKeyEnvelope:
    """Seal a static weight-masking key K_mask using the card's key-gated unlock secret."""
    if len(mask_key) < 16:
        raise ValueError("mask_key must be at least 16 bytes.")
    if len(unlock_secret) < 16:
        raise ValueError("unlock_secret must be at least 16 bytes.")

    salt = os.urandom(_SALT_LEN)
    nonce = os.urandom(_NONCE_LEN)
    aad = _build_aad(model_id, algorithm, protect_ratio, layer_selection, envelope_version)

    kek = _derive_kek(unlock_secret, salt, model_id)
    try:
        ciphertext = AESGCM(bytes(kek)).encrypt(nonce, bytes(mask_key), aad)
    finally:
        secure_zeroize(kek)

    return MaskingKeyEnvelope(
        model_id=model_id,
        algorithm=algorithm,
        protect_ratio=protect_ratio,
        layer_selection=layer_selection,
        wrapped_mask_key=nonce + ciphertext,
        key_salt=salt,
        envelope_version=envelope_version,
    )


def unwrap_mask_key(
    envelope: MaskingKeyEnvelope,
    unlock_secret: bytes | bytearray,
) -> bytearray:
    """Unwrap K_mask into a mutable bytearray (caller must zeroize after forward pass).

    Raises AuthenticationFailedError (Fail-Closed) if the unlock secret is invalid or
    any envelope metadata has been tampered with.
    """
    if len(envelope.wrapped_mask_key) <= _NONCE_LEN:
        raise AuthenticationFailedError("Malformed key envelope ciphertext.")

    nonce = envelope.wrapped_mask_key[:_NONCE_LEN]
    ciphertext = envelope.wrapped_mask_key[_NONCE_LEN:]
    aad = _build_aad(
        envelope.model_id,
        envelope.algorithm,
        envelope.protect_ratio,
        envelope.layer_selection,
        envelope.envelope_version,
    )

    kek = _derive_kek(unlock_secret, envelope.key_salt, envelope.model_id)
    try:
        plaintext = AESGCM(bytes(kek)).decrypt(nonce, ciphertext, aad)
        return bytearray(plaintext)
    except InvalidTag as exc:
        raise AuthenticationFailedError(
            "Key envelope authentication failed (wrong card secret or tampered metadata)."
        ) from exc
    finally:
        secure_zeroize(kek)


def save_envelope(envelope: MaskingKeyEnvelope, path: Path) -> None:
    """Persist a MaskingKeyEnvelope as UTF-8 JSON with base64-encoded binary fields."""
    payload = {
        "envelope_version": envelope.envelope_version,
        "model_id": envelope.model_id,
        "algorithm": envelope.algorithm,
        "protect_ratio": envelope.protect_ratio,
        "layer_selection": envelope.layer_selection,
        "wrapped_mask_key_b64": base64.b64encode(envelope.wrapped_mask_key).decode("ascii"),
        "key_salt_b64": base64.b64encode(envelope.key_salt).decode("ascii"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_envelope(path: Path) -> MaskingKeyEnvelope:
    """Load a persisted MaskingKeyEnvelope JSON file."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return MaskingKeyEnvelope(
        model_id=payload["model_id"],
        algorithm=payload["algorithm"],
        protect_ratio=float(payload["protect_ratio"]),
        layer_selection=payload["layer_selection"],
        wrapped_mask_key=base64.b64decode(payload["wrapped_mask_key_b64"]),
        key_salt=base64.b64decode(payload["key_salt_b64"]),
        envelope_version=payload.get("envelope_version", "1.0"),
    )
