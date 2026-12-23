"""Trace-driven DESFire EV3 hardware anchor simulator for Colab & unit testing.

Models an external smart card whose persistent state (Value File balance, monotonic TMC,
card unlock secret, TMKey) lives strictly outside host VM memory—allowing faithful
simulation of VM snapshot rollback, card removal, wrong-key auth, and balance exhaustion.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core_framework.benchmark_schema import HardwareTraceSummary
from core_framework.hardware_anchor import (
    AuditState,
    AuthenticationFailedError,
    CardAbsentError,
    DebitReceipt,
    HardwareAnchor,
    InsufficientBalanceError,
)


@dataclass
class SimulatedEV3CardState:
    """Persistent non-volatile state residing inside the simulated DESFire EV3 chip."""

    uid: bytes
    auth_key: bytes
    unlock_secret: bytes
    tm_key: bytes
    value_balance: int
    tmc_counter: int = 0
    card_present: bool = True

    @classmethod
    def create_default(
        cls,
        *,
        initial_balance: int = 1000,
        seed: int = 42,
    ) -> SimulatedEV3CardState:
        rng = np.random.default_rng(seed)
        return cls(
            uid=bytes(rng.integers(0, 256, size=7, dtype=np.uint8)),
            auth_key=bytes(rng.integers(0, 256, size=16, dtype=np.uint8)),
            unlock_secret=bytes(rng.integers(0, 256, size=32, dtype=np.uint8)),
            tm_key=bytes(rng.integers(0, 256, size=16, dtype=np.uint8)),
            value_balance=initial_balance,
            tmc_counter=0,
            card_present=True,
        )

    @property
    def uid_hash(self) -> str:
        return hashlib.sha256(self.uid).hexdigest()[:16]


class TraceDrivenEV3Simulator(HardwareAnchor):
    """HardwareAnchor backed by empirical DESFire EV3 latency traces.

    When M2 physical traces are available, pass `trace_summary` (or `trace_summary_path`)
    to inject real measured latency distributions into Colab experiments.
    """

    def __init__(
        self,
        card_state: SimulatedEV3CardState,
        *,
        host_auth_key: bytes | None = None,
        trace_summary: HardwareTraceSummary | None = None,
        inject_sleep: bool = False,
        rng_seed: int = 42,
    ) -> None:
        self._card = card_state
        self._host_auth_key = host_auth_key if host_auth_key is not None else card_state.auth_key
        self._trace_summary = trace_summary or HardwareTraceSummary(
            op_type="full_cycle",
            sample_count=0,
            mean=18.5,
            std=1.8,
            p50=18.2,
            p95=21.6,
            p99=23.4,
            source_hardware="SYNTHETIC_DEFAULT_UNTIL_M2",
        )
        self._inject_sleep = inject_sleep
        self._rng = np.random.default_rng(rng_seed)
        self._authenticated = False
        self._session_ti: bytes | None = None

    @classmethod
    def from_trace_file(
        cls,
        card_state: SimulatedEV3CardState,
        trace_summary_path: Path,
        *,
        host_auth_key: bytes | None = None,
        inject_sleep: bool = True,
        rng_seed: int = 42,
    ) -> TraceDrivenEV3Simulator:
        summary = HardwareTraceSummary.from_json(trace_summary_path)
        return cls(
            card_state=card_state,
            host_auth_key=host_auth_key,
            trace_summary=summary,
            inject_sleep=inject_sleep,
            rng_seed=rng_seed,
        )

    @property
    def anchor_kind(self) -> str:
        return "trace_simulator"

    @property
    def trace_summary(self) -> HardwareTraceSummary:
        return self._trace_summary

    def _sample_latency_ms(self) -> float:
        sample = float(self._rng.normal(self._trace_summary.mean, self._trace_summary.std))
        floor_ms = max(0.5, self._trace_summary.mean * 0.25)
        latency_ms = max(floor_ms, sample)
        if self._inject_sleep:
            time.sleep(latency_ms / 1000.0)
        return latency_ms

    def _ensure_card_present(self) -> None:
        if not self._card.card_present:
            self._authenticated = False
            self._session_ti = None
            raise CardAbsentError("Simulated DESFire EV3 card is absent.")

    def reset_auth_state(self) -> None:
        self._authenticated = False
        self._session_ti = None

    def authenticate_ev2(self) -> None:
        self._ensure_card_present()
        if not hmac.compare_digest(self._host_auth_key, self._card.auth_key):
            self._authenticated = False
            self._session_ti = None
            raise AuthenticationFailedError("EV2 AES-128 mutual authentication failed (wrong key).")
        self._authenticated = True
        self._session_ti = secrets.token_bytes(4)

    def _compute_tmv(self, tmc: int, batch_size: int, remaining_balance: int, nonce: bytes) -> bytes:
        """Compute deterministic 8-byte Transaction MAC Value (TMV) using card-internal TMKey."""
        msg = (
            self._card.uid
            + tmc.to_bytes(4, "little")
            + batch_size.to_bytes(4, "little")
            + remaining_balance.to_bytes(4, "little")
            + nonce
        )
        return hmac.new(self._card.tm_key, msg, hashlib.sha256).digest()[:8]

    def verify_tmv(
        self,
        *,
        tmc: int,
        batch_size: int,
        remaining_balance: int,
        nonce: bytes,
        tmv: bytes,
    ) -> bool:
        """Audit-side helper verifying a hardware-issued TMV against the card's TMKey."""
        expected = self._compute_tmv(tmc, batch_size, remaining_balance, nonce)
        return hmac.compare_digest(expected, tmv)

    def debit_and_fetch_secret(self, batch_size: int, nonce: bytes) -> DebitReceipt:
        self._ensure_card_present()
        if not self._authenticated:
            raise AuthenticationFailedError("EV2 session required prior to debit/read.")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if not nonce:
            raise ValueError("nonce must be non-empty.")
        if self._card.value_balance < batch_size:
            raise InsufficientBalanceError(
                f"Insufficient balance: requested={batch_size}, available={self._card.value_balance}"
            )

        latency_ms = self._sample_latency_ms()

        # Atomic debit + CommitTransaction on card non-volatile memory
        self._card.value_balance -= batch_size
        self._card.tmc_counter += 1
        tmc = self._card.tmc_counter
        remaining = self._card.value_balance
        tmv = self._compute_tmv(tmc, batch_size, remaining, nonce)

        return DebitReceipt(
            unlock_secret=bytearray(self._card.unlock_secret),
            tmc_counter=tmc,
            tmv=tmv,
            remaining_balance=remaining,
            batch_size=batch_size,
            latency_ms=latency_ms,
        )

    def get_audit_state(self) -> AuditState:
        self._ensure_card_present()
        return AuditState(
            tmc_counter=self._card.tmc_counter,
            remaining_balance=self._card.value_balance,
            card_uid_hash=self._card.uid_hash,
        )
