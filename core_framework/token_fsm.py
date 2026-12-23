"""Dual-mode anti-rollback token state machine with Fail-Closed clinical guard.

Supports:
- Strict Per-Inference Mode (Batch = 1): Track 1 clinical imaging. Debits 1 credit per
  inference, unwraps K_mask, yields ephemeral key, and zeroizes immediately on exit.
- Batch Metering Mode (Batch = N): Track 2 high-frequency LLM inference. Atomically
  pre-debits N credits, advances a SHA-256 hash chain for per-step AuditSubTokens,
  and forces hardware re-authorization + zeroization once the batch expires.

Anti-rollback defense:
- Tracks monotonic hardware TMC and expected hardware balance on host side.
- Rejects duplicate nonces, stale/regressed TMCs, or unexpected TMC jumps caused by
  restoring an older VM snapshot while the external smart card continued advancing.
"""

from __future__ import annotations

import hashlib
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from core_framework.hardware_anchor import (
    DebitReceipt,
    HardwareAnchor,
    RollbackDetectedError,
    secure_zeroize,
)
from core_framework.key_envelope import unwrap_mask_key
from core_framework.masking_contract import MaskingKeyEnvelope
from core_framework.token_state_machine import (
    AuditSubToken,
    MeteringMode,
    TokenStateMachine,
)


@dataclass(frozen=True)
class HostFSMStateSnapshot:
    """Serializable host-side state used to simulate VM snapshot rollback in tests."""

    last_committed_tmc: int
    last_observed_balance: int | None
    batch_remaining: int
    batch_step_index: int
    batch_tmc: int
    batch_tmv: bytes
    hash_chain_tip: bytes
    cached_mask_key_copy: bytes | None
    seen_nonces: frozenset[bytes]


class DualModeTokenFSM(TokenStateMachine):
    """Concrete Fail-Closed token state machine for Strict (Batch=1) and Batch (Batch=N) modes."""

    def __init__(
        self,
        anchor: HardwareAnchor,
        envelope: MaskingKeyEnvelope,
        *,
        mode: MeteringMode = MeteringMode.STRICT,
        batch_size: int = 1,
        verify_card_continuity_on_batch_step: bool = False,
    ) -> None:
        if mode == MeteringMode.STRICT and batch_size != 1:
            raise ValueError("STRICT metering mode requires batch_size == 1.")
        if mode == MeteringMode.BATCH and batch_size < 1:
            raise ValueError("BATCH metering mode requires batch_size >= 1.")

        self._anchor = anchor
        self._envelope = envelope
        self._mode = mode
        self._batch_size = batch_size
        self._verify_card_continuity_on_batch_step = verify_card_continuity_on_batch_step

        self._last_committed_tmc: int = 0
        self._last_observed_balance: int | None = None
        self._seen_nonces: set[bytes] = set()
        self._last_hardware_latency_ms: float = 0.0

        # Active batch session state (cleared immediately upon exhaustion or zeroize_all)
        self._batch_remaining: int = 0
        self._batch_step_index: int = 0
        self._batch_tmc: int = 0
        self._batch_tmv: bytes = b""
        self._hash_chain_tip: bytes = b""
        self._cached_batch_mask_key: bytearray | None = None

    @property
    def mode(self) -> MeteringMode:
        return self._mode

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def last_committed_tmc(self) -> int:
        return self._last_committed_tmc

    @property
    def last_hardware_latency_ms(self) -> float:
        return self._last_hardware_latency_ms

    @property
    def batch_remaining(self) -> int:
        return self._batch_remaining

    def _validate_nonce(self, nonce: bytes) -> None:
        if len(nonce) < 8:
            raise ValueError("Nonce must be at least 8 bytes.")
        if nonce in self._seen_nonces:
            raise RollbackDetectedError("Duplicate challenge nonce detected (replay attempt).")
        self._seen_nonces.add(nonce)

    def _verify_hardware_monotonicity(self, receipt: DebitReceipt) -> None:
        """Detect replay or VM snapshot rollback using external card TMC & balance invariants."""
        if receipt.tmc_counter <= self._last_committed_tmc:
            raise RollbackDetectedError(
                f"Hardware TMC did not advance: received={receipt.tmc_counter}, "
                f"last_committed={self._last_committed_tmc}."
            )
        if (
            self._last_committed_tmc > 0
            and receipt.tmc_counter != self._last_committed_tmc + 1
        ):
            raise RollbackDetectedError(
                f"Discontinuous hardware TMC jump detected (possible VM snapshot rollback): "
                f"expected={self._last_committed_tmc + 1}, actual={receipt.tmc_counter}."
            )
        if self._last_observed_balance is not None:
            expected_balance = self._last_observed_balance - receipt.batch_size
            if receipt.remaining_balance != expected_balance:
                raise RollbackDetectedError(
                    f"Hardware balance mismatch (possible VM rollback): "
                    f"expected={expected_balance}, actual={receipt.remaining_balance}."
                )

    def _debit_and_unwrap(self, debit_count: int, nonce: bytes) -> tuple[bytearray, DebitReceipt]:
        self._anchor.reset_auth_state()
        self._anchor.authenticate_ev2()
        receipt = self._anchor.debit_and_fetch_secret(debit_count, nonce)
        try:
            self._verify_hardware_monotonicity(receipt)
            mask_key = unwrap_mask_key(self._envelope, receipt.unlock_secret)
        except Exception:
            receipt.zeroize()
            self.zeroize_all()
            raise
        finally:
            receipt.zeroize()

        self._last_committed_tmc = receipt.tmc_counter
        self._last_observed_balance = receipt.remaining_balance
        self._last_hardware_latency_ms = receipt.latency_ms
        return mask_key, receipt

    def _advance_hash_chain(self, step_index: int, nonce: bytes) -> str:
        digest = hashlib.sha256(
            self._hash_chain_tip + step_index.to_bytes(4, "big") + nonce
        ).digest()
        self._hash_chain_tip = digest
        return digest.hex()

    def acquire_inference_key(self, nonce: bytes | None = None) -> tuple[bytearray, AuditSubToken]:
        """Fail-Closed acquisition of an ephemeral K_mask copy and tamper-evident AuditSubToken."""
        challenge = nonce if nonce is not None else secrets.token_bytes(16)
        self._validate_nonce(challenge)

        if self._mode == MeteringMode.STRICT:
            mask_key, receipt = self._debit_and_unwrap(1, challenge)
            step_hash = hashlib.sha256(
                receipt.tmv + receipt.tmc_counter.to_bytes(4, "big") + challenge
            ).hexdigest()
            token = AuditSubToken(
                batch_tmc=receipt.tmc_counter,
                batch_tmv_hex=receipt.tmv.hex(),
                step_index=1,
                sub_token_hex=step_hash,
                remaining_in_batch=0,
            )
            return mask_key, token

        # Batch Metering Mode
        if self._batch_remaining == 0 or self._cached_batch_mask_key is None:
            mask_key, receipt = self._debit_and_unwrap(self._batch_size, challenge)
            self._cached_batch_mask_key = mask_key
            self._batch_remaining = self._batch_size
            self._batch_step_index = 0
            self._batch_tmc = receipt.tmc_counter
            self._batch_tmv = receipt.tmv
            self._hash_chain_tip = hashlib.sha256(
                receipt.tmv + receipt.tmc_counter.to_bytes(4, "big") + challenge
            ).digest()
        else:
            self._last_hardware_latency_ms = 0.0
            if self._verify_card_continuity_on_batch_step:
                audit = self._anchor.get_audit_state()
                if audit.tmc_counter != self._last_committed_tmc:
                    self.zeroize_all()
                    raise RollbackDetectedError(
                        f"Card TMC diverged mid-batch (VM rollback detected): "
                        f"host={self._last_committed_tmc}, card={audit.tmc_counter}."
                    )

        self._batch_step_index += 1
        self._batch_remaining -= 1
        sub_token_hex = self._advance_hash_chain(self._batch_step_index, challenge)

        # Return an isolated ephemeral copy for the caller's forward pass
        ephemeral_key = bytearray(self._cached_batch_mask_key)
        token = AuditSubToken(
            batch_tmc=self._batch_tmc,
            batch_tmv_hex=self._batch_tmv.hex(),
            step_index=self._batch_step_index,
            sub_token_hex=sub_token_hex,
            remaining_in_batch=self._batch_remaining,
        )

        # Immediately purge cached batch secret once final inference of batch is issued
        if self._batch_remaining == 0:
            self._clear_batch_cache()

        return ephemeral_key, token

    def _clear_batch_cache(self) -> None:
        if self._cached_batch_mask_key is not None:
            secure_zeroize(self._cached_batch_mask_key)
            self._cached_batch_mask_key = None
        self._batch_remaining = 0
        self._batch_step_index = 0
        self._hash_chain_tip = b""

    def release_inference_key(self, key_buffer: bytearray) -> None:
        secure_zeroize(key_buffer)

    def zeroize_all(self) -> None:
        self._clear_batch_cache()

    @contextmanager
    def authorize_inference(
        self,
        nonce: bytes | None = None,
    ) -> Iterator[tuple[bytearray, AuditSubToken]]:
        """Context manager guaranteeing ephemeral key zeroization even if forward pass raises."""
        key_buf, token = self.acquire_inference_key(nonce=nonce)
        try:
            yield key_buf, token
        finally:
            self.release_inference_key(key_buf)

    def export_host_snapshot(self) -> HostFSMStateSnapshot:
        """Capture host-only RAM/disk state (excluding external smart card) for rollback tests."""
        return HostFSMStateSnapshot(
            last_committed_tmc=self._last_committed_tmc,
            last_observed_balance=self._last_observed_balance,
            batch_remaining=self._batch_remaining,
            batch_step_index=self._batch_step_index,
            batch_tmc=self._batch_tmc,
            batch_tmv=self._batch_tmv,
            hash_chain_tip=self._hash_chain_tip,
            cached_mask_key_copy=(
                bytes(self._cached_batch_mask_key)
                if self._cached_batch_mask_key is not None
                else None
            ),
            seen_nonces=frozenset(self._seen_nonces),
        )

    def restore_host_snapshot(self, snapshot: HostFSMStateSnapshot) -> None:
        """Simulate an adversary rolling back the host VM to a previously captured snapshot."""
        self._clear_batch_cache()
        self._last_committed_tmc = snapshot.last_committed_tmc
        self._last_observed_balance = snapshot.last_observed_balance
        self._batch_remaining = snapshot.batch_remaining
        self._batch_step_index = snapshot.batch_step_index
        self._batch_tmc = snapshot.batch_tmc
        self._batch_tmv = snapshot.batch_tmv
        self._hash_chain_tip = snapshot.hash_chain_tip
        self._cached_batch_mask_key = (
            bytearray(snapshot.cached_mask_key_copy)
            if snapshot.cached_mask_key_copy is not None
            else None
        )
        self._seen_nonces = set(snapshot.seen_nonces)
