"""Hardware-agnostic trust anchor contract aligned with DESFire EV3 capabilities.

Layer 1 (Key Custody): AuthenticateEV2First + FULL Secure Messaging + key-gated secret read.
Layer 2 (Anti-Rollback Metering & Audit): Irreversible Value File Debit + CommitTransaction
returning monotonic hardware Transaction MAC Counter (TMC) and Transaction MAC Value (TMV).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum


class AuthState(str, Enum):
    """Canonical authorization outcomes logged in Benchmark CSV and Fail-Closed guards."""

    VALID = "valid"
    NO_CARD = "no_card"
    WRONG_KEY = "wrong_key"
    ZERO_TOKEN = "zero_token"
    ROLLBACK_ATTEMPT = "rollback_attempt"
    COMM_ERROR = "comm_error"


class HardwareAnchorError(RuntimeError):
    """Base Fail-Closed exception raised when hardware authorization cannot be granted."""

    def __init__(self, message: str, auth_state: AuthState) -> None:
        super().__init__(message)
        self.auth_state = auth_state


class CardAbsentError(HardwareAnchorError):
    """Raised when no smart card or reader is present."""

    def __init__(self, message: str = "Smart card absent or reader disconnected.") -> None:
        super().__init__(message, AuthState.NO_CARD)


class AuthenticationFailedError(HardwareAnchorError):
    """Raised when EV2 mutual authentication or key validation fails."""

    def __init__(self, message: str = "EV2 mutual authentication failed.") -> None:
        super().__init__(message, AuthState.WRONG_KEY)


class InsufficientBalanceError(HardwareAnchorError):
    """Raised when the hardware value file has insufficient credits for the requested batch."""

    def __init__(self, message: str = "Hardware value file balance exhausted.") -> None:
        super().__init__(message, AuthState.ZERO_TOKEN)


class RollbackDetectedError(HardwareAnchorError):
    """Raised when host state diverges from monotonic hardware TMC or balance constraints."""

    def __init__(self, message: str = "VM snapshot rollback or replay detected.") -> None:
        super().__init__(message, AuthState.ROLLBACK_ATTEMPT)


def secure_zeroize(buf: bytearray) -> None:
    """Overwrite a mutable secret buffer in-place with zero bytes."""
    for i in range(len(buf)):
        buf[i] = 0


@dataclass(frozen=True)
class AuditState:
    """Read-only snapshot of hardware monotonic audit state."""

    tmc_counter: int
    remaining_balance: int
    card_uid_hash: str


@dataclass
class DebitReceipt:
    """Atomic receipt returned after a committed hardware debit and secret fetch."""

    unlock_secret: bytearray
    tmc_counter: int
    tmv: bytes
    remaining_balance: int
    batch_size: int
    latency_ms: float

    def zeroize(self) -> None:
        """Clear the in-memory unlock secret immediately after key unwrapping."""
        secure_zeroize(self.unlock_secret)


class HardwareAnchor(ABC):
    """Abstract interface shared by physical DESFire EV3 and Trace-Driven Colab simulator.

    Designed to remain hardware-agnostic so future extensions (Java Card JCOP 4 P71,
    NXP EdgeLock SE050/SE051) can implement the exact same contract.
    """

    @property
    @abstractmethod
    def anchor_kind(self) -> str:
        """Identifier of the concrete trust anchor (e.g., 'desfire_ev3', 'trace_simulator')."""

    @abstractmethod
    def reset_auth_state(self) -> None:
        """Explicitly clear card/session auth state prior to new commands.

        Required because PC/SC reset alone does not clear active DESFire EV2 auth state.
        """

    @abstractmethod
    def authenticate_ev2(self) -> None:
        """Execute AES-128 mutual authentication (AuthenticateEV2First) and open FULL channel."""

    @abstractmethod
    def debit_and_fetch_secret(self, batch_size: int, nonce: bytes) -> DebitReceipt:
        """Atomically debit value file, commit transaction for TMC/TMV, and fetch unlock secret.

        Must raise a HardwareAnchorError subclass (Fail-Closed) on any violation.
        """

    @abstractmethod
    def get_audit_state(self) -> AuditState:
        """Query current monotonic TMC counter and remaining value file balance."""
