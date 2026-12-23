"""Dual-mode anti-rollback token state machine contract with Fail-Closed clinical guard."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum


class MeteringMode(str, Enum):
    """Inference metering regimes matching Track 1 (Strict) and Track 2 (Batch)."""

    STRICT = "strict"  # Batch = 1: per-inference hardware debit + immediate zeroization
    BATCH = "batch"  # Batch = N: atomic pre-debit + local hash-chain audit sub-tokens


@dataclass(frozen=True)
class AuditSubToken:
    """Tamper-evident audit record binding an inference step to hardware TMC/TMV."""

    batch_tmc: int
    batch_tmv_hex: str
    step_index: int
    sub_token_hex: str
    remaining_in_batch: int


class TokenStateMachine(ABC):
    """Abstract Fail-Closed state machine orchestrating hardware debits and key lifecycles."""

    @property
    @abstractmethod
    def mode(self) -> MeteringMode:
        """Active metering mode (STRICT or BATCH)."""

    @property
    @abstractmethod
    def last_committed_tmc(self) -> int:
        """Highest hardware Transaction MAC Counter observed by this session."""

    @abstractmethod
    def acquire_inference_key(self, nonce: bytes) -> tuple[bytearray, AuditSubToken]:
        """Authorize one inference step and return (ephemeral_mask_key, audit_sub_token).

        MUST enforce Fail-Closed semantics: raise a HardwareAnchorError subclass before
        inference runs if card presence, key validity, balance, or TMC monotonicity fails.
        """

    @abstractmethod
    def release_inference_key(self, key_buffer: bytearray) -> None:
        """Zeroize ephemeral key buffer immediately upon forward-pass completion."""

    @abstractmethod
    def zeroize_all(self) -> None:
        """Purge all in-memory secrets and invalidate any remaining local batch allowance."""
