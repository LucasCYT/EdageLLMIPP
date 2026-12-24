"""Clean-room academic Python driver and HardwareAnchor for NXP MIFARE DESFire EV3.

Uses an independent public research AID (`0xED6E01`), standard NXP AN12343 EV2 AES-128
mutual authentication, FULL Secure Messaging, key-gated secret storage, irreversible Value
File debit, and hardware CommitTransaction Transaction MAC (`TMC` + `TMV`).
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from dataclasses import dataclass
from typing import Any

from core_framework.hardware_anchor import (
    AuditState,
    AuthenticationFailedError,
    AuthState,
    CardAbsentError,
    DebitReceipt,
    HardwareAnchor,
    HardwareAnchorError,
    InsufficientBalanceError,
)
from hardware_bench.desfire_crypto import (
    Ev2Session,
    aes_cbc_decrypt,
    aes_cbc_encrypt,
    rotl1,
)

# Public academic research application layout (strictly independent of any commercial AID)
ACADEMIC_RESEARCH_AID = 0xED6E01
SECRET_FILE_NO = 0x00
VALUE_FILE_NO = 0x01
TMAC_FILE_NO = 0x02

# Default open-reproducibility lab keys (zero commercial sensitivity; test cards only)
DEFAULT_LAB_MASTER_KEY = bytes(range(0xA0, 0xB0))  # Key 0: App Master Key
DEFAULT_LAB_SECRET_KEY = bytes(range(0xB0, 0xC0))  # Key 1: Secret File Read Key
DEFAULT_LAB_METER_KEY = bytes(range(0xC0, 0xD0))  # Key 2: Value File Debit / GetValue Key
DEFAULT_LAB_TMAC_KEY = bytes(range(0xD0, 0xE0))  # Transaction MAC Key (AES-128)
FACTORY_AES_ZERO_KEY = b"\x00" * 16

_MAX_APDU_CHUNK = 47  # Safe ISO 7816 short-APDU chunk ceiling for ACR122U + DESFire EV3


class DesfireStatusError(HardwareAnchorError):
    """Raised when DESFire EV3 returns a non-zero status code (SW2 != 0x00)."""

    def __init__(self, ins: int, sw1: int, sw2: int, message: str = "") -> None:
        self.ins = ins
        self.sw1 = sw1
        self.sw2 = sw2
        state = AuthState.COMM_ERROR
        if sw2 in (0xAE, 0x9D):
            state = AuthState.WRONG_KEY
        elif sw2 == 0xBE:
            state = AuthState.ZERO_TOKEN
        detail = f"DESFire INS=0x{ins:02X} failed with SW={sw1:02X}{sw2:02X}"
        if message:
            detail = f"{detail}: {message}"
        super().__init__(detail, state)


@dataclass(frozen=True)
class CommitResult:
    """Result returned by DESFire EV3 CommitTransaction (optionally carrying TMC + TMV)."""

    tmc: int | None
    tmv: bytes | None


class PcscCardLink:
    """Thin PC/SC transport with reader enumeration retries and clean disconnect reset."""

    def __init__(self, reader_filter: str | None = None, *, retries: int = 5) -> None:
        from smartcard.Exceptions import CardConnectionException, NoCardException  # type: ignore
        from smartcard.System import readers  # type: ignore

        rlist: list[Any] = []
        for _ in range(retries):
            rlist = list(readers())
            if rlist:
                break
            time.sleep(0.3)

        if not rlist:
            raise CardAbsentError("No PC/SC smart card reader detected.")

        chosen = None
        for r in rlist:
            if reader_filter is None or reader_filter.lower() in str(r).lower():
                chosen = r
                break
        if chosen is None:
            raise CardAbsentError(f"No reader matching filter '{reader_filter}'.")

        self.reader_name = str(chosen)
        self._conn = chosen.createConnection()
        try:
            self._conn.connect()
        except (NoCardException, CardConnectionException) as exc:
            raise CardAbsentError(f"Smart card absent on reader '{self.reader_name}'.") from exc

    def transmit(self, apdu: bytes) -> tuple[bytes, int, int]:
        from smartcard.Exceptions import CardConnectionException, NoCardException  # type: ignore

        try:
            data, sw1, sw2 = self._conn.transmit(list(apdu))
        except (NoCardException, CardConnectionException) as exc:
            raise CardAbsentError("Card removed or PC/SC link interrupted during APDU.") from exc
        return bytes(data), int(sw1), int(sw2)

    def get_uid(self) -> bytes:
        data, sw1, sw2 = self.transmit(bytes((0xFF, 0xCA, 0x00, 0x00, 0x00)))
        if (sw1, sw2) != (0x90, 0x00):
            raise CardAbsentError(f"PC/SC Get UID failed with SW={sw1:02X}{sw2:02X}")
        return data

    def close(self) -> None:
        from contextlib import suppress

        with suppress(OSError, RuntimeError, Exception):
            self._conn.disconnect()


def _wrap_native_apdu(ins: int, payload: bytes = b"") -> bytes:
    """Wrap a DESFire native command in ISO 7816-4 CLA=0x90 framing."""
    if payload:
        return bytes((0x90, ins, 0x00, 0x00, len(payload))) + payload + b"\x00"
    return bytes((0x90, ins, 0x00, 0x00, 0x00))


class DESFireEV3Client:
    """Low-level DESFire EV3 command client supporting EV2 AES-128 and FULL Secure Messaging."""

    def __init__(self, link: PcscCardLink) -> None:
        self._link = link
        self._session: Ev2Session | None = None

    @property
    def session(self) -> Ev2Session | None:
        return self._session

    def _transceive_single(self, ins: int, payload: bytes = b"") -> tuple[bytes, int]:
        """Send one single native APDU frame without auto-continuing 0xAF (for auth handshakes)."""
        resp, sw1, sw2 = self._link.transmit(_wrap_native_apdu(ins, payload))
        if sw1 != 0x91:
            raise DesfireStatusError(ins, sw1, sw2, "Unexpected SW1 (expected 0x91)")
        return resp, sw2

    def _transceive_chained(self, ins: int, payload: bytes = b"") -> tuple[bytes, int]:
        """Send potentially multi-frame command (chunking at 47B via 0xAF) and collect all frames."""
        offset = 0
        cur_ins = ins
        while True:
            chunk = payload[offset : offset + _MAX_APDU_CHUNK]
            offset += len(chunk)
            apdu = _wrap_native_apdu(cur_ins, chunk)
            resp, sw1, sw2 = self._link.transmit(apdu)
            if sw1 != 0x91:
                raise DesfireStatusError(ins, sw1, sw2, "Unexpected SW1 (expected 0x91)")
            if offset < len(payload):
                if sw2 != 0xAF:
                    raise DesfireStatusError(ins, sw1, sw2, "Expected 0xAF during multi-frame send")
                cur_ins = 0xAF
                continue
            break

        collected = bytearray(resp)
        while sw2 == 0xAF:
            more, sw1, sw2 = self._link.transmit(_wrap_native_apdu(0xAF))
            if sw1 != 0x91:
                raise DesfireStatusError(ins, sw1, sw2, "Unexpected SW1 during multi-frame recv")
            collected.extend(more)

        return bytes(collected), sw2

    def _send_plain(self, ins: int, payload: bytes = b"") -> bytes:
        data, sw2 = self._transceive_chained(ins, payload)
        if sw2 != 0x00:
            raise DesfireStatusError(ins, 0x91, sw2)
        return data

    def _send_ev2_mac(self, ins: int, cmd_header: bytes = b"") -> bytes:
        """Execute an EV2 MAC-protected command (no encrypted payload) and verify response MAC."""
        if self._session is None:
            raise AuthenticationFailedError("Active EV2 session required.")
        sess = self._session
        mac_in = bytes((ins,)) + sess.ctr_le16() + sess.ti + cmd_header
        cmd_mac = sess.mac_t(mac_in)
        raw, sw2 = self._transceive_chained(ins, cmd_header + cmd_mac)
        if sw2 != 0x00:
            self._session = None
            raise DesfireStatusError(ins, 0x91, sw2)

        sess.cmd_ctr += 1
        if len(raw) < 8:
            raise DesfireStatusError(ins, 0x91, sw2, "EV2 response too short for MAC")
        resp_body, resp_mac = raw[:-8], raw[-8:]
        expected = sess.mac_t(bytes((sw2,)) + sess.ctr_le16() + sess.ti + resp_body)
        if not hmac.compare_digest(expected, resp_mac):
            self._session = None
            raise AuthenticationFailedError("EV2 response MAC verification failed.")
        return resp_body

    def _send_ev2_full(
        self,
        ins: int,
        cmd_header: bytes = b"",
        cmd_data: bytes | None = None,
        *,
        expect_encrypted_response: bool = False,
        expect_response_mac: bool = True,
    ) -> bytes:
        """Execute an EV2 FULL Secure Messaging command with mandatory padding and MAC checks."""
        if self._session is None:
            raise AuthenticationFailedError("Active EV2 session required.")
        sess = self._session
        enc_data = sess.encrypt_cmd_data(cmd_data) if cmd_data is not None else b""
        mac_in = bytes((ins,)) + sess.ctr_le16() + sess.ti + cmd_header + enc_data
        cmd_mac = sess.mac_t(mac_in)

        raw, sw2 = self._transceive_chained(ins, cmd_header + enc_data + cmd_mac)
        if sw2 != 0x00:
            self._session = None
            if sw2 == 0xBE:
                raise InsufficientBalanceError("DESFire Value File boundary/balance exceeded.")
            raise DesfireStatusError(ins, 0x91, sw2)

        sess.cmd_ctr += 1
        if not expect_response_mac:
            return raw
        if len(raw) < 8:
            raise DesfireStatusError(ins, 0x91, sw2, "EV2 FULL response missing 8-byte MAC")
        resp_body, resp_mac = raw[:-8], raw[-8:]
        expected = sess.mac_t(bytes((sw2,)) + sess.ctr_le16() + sess.ti + resp_body)
        if not hmac.compare_digest(expected, resp_mac):
            self._session = None
            raise AuthenticationFailedError("EV2 FULL response MAC verification failed.")

        if expect_encrypted_response and resp_body:
            return sess.decrypt_resp_data(resp_body)
        return resp_body

    # --- PICC & Application Management ---

    def select_application(self, aid: int) -> None:
        """Select PICC (0x000000) or an application AID; always clears prior EV2 session."""
        self._session = None
        self._send_plain(0x5A, aid.to_bytes(3, "little"))

    def get_application_ids(self) -> list[int]:
        raw = self._send_plain(0x6A)
        return [int.from_bytes(raw[i : i + 3], "little") for i in range(0, len(raw), 3)]

    def create_application_aes(self, aid: int, *, key_settings: int = 0x0F, num_keys: int = 3) -> None:
        """Create an AES application (KeySett2 bit 7 = 0x80 selects AES-128 keys)."""
        payload = aid.to_bytes(3, "little") + bytes((key_settings, 0x80 | (num_keys & 0x0F)))
        self._send_plain(0xCA, payload)

    def delete_application(self, aid: int) -> None:
        self._send_plain(0xDA, aid.to_bytes(3, "little"))

    def authenticate_ev2_first(self, key_no: int, aes_key: bytes) -> Ev2Session:
        """Run NXP DESFire EV2 AES-128 mutual authentication (INS 0x71)."""
        if len(aes_key) != 16:
            raise ValueError("AES-128 key must be 16 bytes.")
        self._session = None
        resp1, sw2 = self._transceive_single(0x71, bytes((key_no & 0x0F, 0x00)))
        if sw2 != 0xAF or len(resp1) != 16:
            raise AuthenticationFailedError(f"AuthenticateEV2First step 1 failed (SW2=0x{sw2:02X}).")

        zero_iv = b"\x00" * 16
        rnd_b = aes_cbc_decrypt(aes_key, zero_iv, resp1)
        rnd_a = secrets.token_bytes(16)
        token_ab = aes_cbc_encrypt(aes_key, zero_iv, rnd_a + rotl1(rnd_b))

        resp2, sw2_2 = self._transceive_single(0xAF, token_ab)
        if sw2_2 != 0x00 or len(resp2) != 32:
            raise AuthenticationFailedError(
                f"AuthenticateEV2First step 2 rejected (wrong key or auth error, SW2=0x{sw2_2:02X})."
            )

        plain2 = aes_cbc_decrypt(aes_key, zero_iv, resp2)
        ti = plain2[0:4]
        rnd_a_rot = plain2[4:20]
        if not hmac.compare_digest(rnd_a_rot, rotl1(rnd_a)):
            raise AuthenticationFailedError("Card mutual authentication RndA verification failed.")

        self._session = Ev2Session.derive(
            key_no=key_no,
            app_key=aes_key,
            rnd_a=rnd_a,
            rnd_b=rnd_b,
            ti=ti,
        )
        return self._session

    @staticmethod
    def _desfire_crc32(data: bytes) -> int:
        """NXP DESFire CRC32: IEEE polynomial, 0xFFFFFFFF init, NO final XOR inversion."""
        import zlib

        return (zlib.crc32(data) ^ 0xFFFFFFFF) & 0xFFFFFFFF

    def change_key_ev2(
        self,
        *,
        key_no: int,
        new_key: bytes,
        old_key: bytes,
        key_version: int = 0x01,
    ) -> None:
        """Change an AES-128 application key under an active Key 0 EV2 session."""
        if self._session is None:
            raise AuthenticationFailedError("Must authenticate with Key 0 before ChangeKey.")

        if key_no == self._session.key_no:
            cmd_data = new_key + bytes((key_version,))
        else:
            xored = bytes(a ^ b for a, b in zip(new_key, old_key, strict=True))
            crc_new = self._desfire_crc32(new_key)
            cmd_data = xored + bytes((key_version,)) + crc_new.to_bytes(4, "little")

        changing_self = key_no == self._session.key_no
        self._send_ev2_full(
            0xC4,
            bytes((key_no & 0x0F,)),
            cmd_data,
            expect_response_mac=not changing_self,
        )
        if changing_self:
            self._session = None

    # --- File Creation & Operations ---

    @staticmethod
    def _encode_access_rights(read_k: int, write_k: int, rw_k: int, change_k: int) -> bytes:
        """Encode 4-nibble DESFire access rights into 2 little-endian bytes."""
        # Byte 0 (LSB): (RW << 4) | Change ; Byte 1 (MSB): (Read << 4) | Write
        b0 = ((rw_k & 0x0F) << 4) | (change_k & 0x0F)
        b1 = ((read_k & 0x0F) << 4) | (write_k & 0x0F)
        return bytes((b0, b1))

    def create_std_data_file(
        self,
        file_no: int,
        size: int,
        *,
        read_key: int,
        write_key: int = 0,
        rw_key: int = 0,
        change_key: int = 0,
        comm_mode: int = 0x03,
    ) -> None:
        header = (
            bytes((file_no, comm_mode))
            + self._encode_access_rights(read_key, write_key, rw_key, change_key)
            + size.to_bytes(3, "little")
        )
        self._send_ev2_mac(0xCD, header)

    def create_value_file(
        self,
        file_no: int,
        *,
        lower_limit: int,
        upper_limit: int,
        initial_value: int,
        read_key: int,
        write_key: int = 0,
        rw_key: int = 0,
        change_key: int = 0,
        comm_mode: int = 0x03,
    ) -> None:
        header = (
            bytes((file_no, comm_mode))
            + self._encode_access_rights(read_key, write_key, rw_key, change_key)
            + lower_limit.to_bytes(4, "little", signed=True)
            + upper_limit.to_bytes(4, "little", signed=True)
            + initial_value.to_bytes(4, "little", signed=True)
            + b"\x00"  # LimitedCredit disabled (strictly irreversible debit for Key 2)
        )
        self._send_ev2_mac(0xCC, header)

    def create_transaction_mac_file(
        self,
        file_no: int,
        *,
        tm_key: bytes,
        tm_key_version: int = 0x01,
        tmc_limit: int | None = None,
        read_key: int = 2,
        change_key: int = 0,
    ) -> None:
        """Create DESFire EV3 Transaction MAC File (INS 0xCE) to enable hardware TMC/TMV output."""
        if len(tm_key) != 16:
            raise ValueError("Transaction MAC key must be 16-byte AES-128.")
        # FileOption: bits 0..1 = CommMode (0x03 FULL), bit 5 (0x20) = TMCLimitPresent
        file_option = 0x03 | (0x20 if tmc_limit is not None else 0x00)
        # Header: FileNo || FileOption || AccessRights(2B) || TMKeyOption(0x02=AES)
        header = (
            bytes((file_no, file_option))
            + self._encode_access_rights(read_key, 0x0F, 0x0F, change_key)
            + b"\x02"
        )
        cmd_data = tm_key + bytes((tm_key_version,))
        if tmc_limit is not None:
            cmd_data += tmc_limit.to_bytes(4, "little")
        self._send_ev2_full(0xCE, header, cmd_data)

    def get_file_ids(self) -> list[int]:
        raw = self._send_ev2_mac(0x6F, b"")
        return list(raw)

    def write_data_full(self, file_no: int, offset: int, data: bytes) -> None:
        header = bytes((file_no,)) + offset.to_bytes(3, "little") + len(data).to_bytes(3, "little")
        self._send_ev2_full(0x3D, header, data)

    def read_data_full(self, file_no: int, offset: int, length: int) -> bytes:
        header = bytes((file_no,)) + offset.to_bytes(3, "little") + length.to_bytes(3, "little")
        return self._send_ev2_full(0xBD, header, None, expect_encrypted_response=True)

    def get_value_full(self, file_no: int) -> int:
        raw = self._send_ev2_full(0x6C, bytes((file_no,)), None, expect_encrypted_response=True)
        return int.from_bytes(raw[:4], "little", signed=True)

    def debit_full(self, file_no: int, amount: int) -> None:
        if amount < 1:
            raise ValueError(f"Debit amount must be >= 1, got {amount}")
        self._send_ev2_full(0xDC, bytes((file_no,)), amount.to_bytes(4, "little", signed=True))

    def commit_transaction(self, *, return_tmac: bool = True) -> CommitResult:
        """Commit pending Value File debit; option 0x01 returns hardware TMC(4B) + TMV(8B)."""
        if return_tmac:
            raw = self._send_ev2_mac(0xC7, b"\x01")
            if len(raw) >= 12:
                return CommitResult(
                    tmc=int.from_bytes(raw[0:4], "little"),
                    tmv=raw[4:12],
                )
        self._send_ev2_mac(0xC7, b"")
        return CommitResult(tmc=None, tmv=None)

    def read_tmac_counter(self, file_no: int = TMAC_FILE_NO) -> tuple[int, bytes]:
        """Read current Transaction MAC Counter (4B) and last TMV (8B) from TMAC file."""
        raw = self._send_ev2_full(
            0xBD,
            bytes((file_no,)) + (0).to_bytes(3, "little") + (12).to_bytes(3, "little"),
            None,
            expect_encrypted_response=True,
        )
        return int.from_bytes(raw[0:4], "little"), raw[4:12]


class DESFireEV3Anchor(HardwareAnchor):
    """Physical NXP MIFARE DESFire EV3 implementation of `core_framework.HardwareAnchor`."""

    def __init__(
        self,
        *,
        aid: int = ACADEMIC_RESEARCH_AID,
        secret_key: bytes = DEFAULT_LAB_SECRET_KEY,
        meter_key: bytes = DEFAULT_LAB_METER_KEY,
        reader_filter: str | None = None,
        use_hardware_tmac: bool = True,
    ) -> None:
        self._aid = aid
        self._secret_key = secret_key
        self._meter_key = meter_key
        self._use_hardware_tmac = use_hardware_tmac
        self._link = PcscCardLink(reader_filter=reader_filter)
        self._client = DESFireEV3Client(self._link)
        self._uid = self._link.get_uid()
        self._uid_hash = hashlib.sha256(self._uid).hexdigest()[:16]
        self._cached_unlock_secret: bytes | None = None
        self._authenticated = False

    @property
    def anchor_kind(self) -> str:
        return "desfire_ev3"

    @property
    def reader_name(self) -> str:
        return self._link.reader_name

    @property
    def uid_hex(self) -> str:
        return self._uid.hex()

    def close(self) -> None:
        self._cached_unlock_secret = None
        self._link.close()

    def reset_auth_state(self) -> None:
        self._authenticated = False
        self._client.select_application(self._aid)

    def authenticate_ev2(self) -> None:
        # Phase 1: Authenticate Key 1 (key-gated secret) & read 32-byte Unlock Secret
        self._client.authenticate_ev2_first(1, self._secret_key)
        self._cached_unlock_secret = self._client.read_data_full(SECRET_FILE_NO, 0, 32)
        # Phase 2: Switch to Key 2 (strictly debit/get-value privilege)
        self._client.authenticate_ev2_first(2, self._meter_key)
        self._authenticated = True

    def debit_and_fetch_secret(self, batch_size: int, nonce: bytes) -> DebitReceipt:
        del nonce  # Bound into host hash-chain; hardware signs exact transaction via EV2 + TMAC
        if not self._authenticated or self._cached_unlock_secret is None:
            raise AuthenticationFailedError("authenticate_ev2() must precede debit_and_fetch_secret().")

        t0 = time.perf_counter()
        self._client.debit_full(VALUE_FILE_NO, batch_size)
        commit_res = self._client.commit_transaction(return_tmac=self._use_hardware_tmac)
        remaining = self._client.get_value_full(VALUE_FILE_NO)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        tmc = commit_res.tmc if commit_res.tmc is not None else 0
        tmv = commit_res.tmv if commit_res.tmv is not None else b"\x00" * 8
        secret_buf = bytearray(self._cached_unlock_secret)
        self._cached_unlock_secret = None

        return DebitReceipt(
            unlock_secret=secret_buf,
            tmc_counter=tmc,
            tmv=tmv,
            remaining_balance=remaining,
            batch_size=batch_size,
            latency_ms=latency_ms,
        )

    def get_audit_state(self) -> AuditState:
        self._client.select_application(self._aid)
        self._client.authenticate_ev2_first(2, self._meter_key)
        remaining = self._client.get_value_full(VALUE_FILE_NO)
        tmc = 0
        if self._use_hardware_tmac:
            tmc, _ = self._client.read_tmac_counter(TMAC_FILE_NO)
        return AuditState(
            tmc_counter=tmc,
            remaining_balance=remaining,
            card_uid_hash=self._uid_hash,
        )
