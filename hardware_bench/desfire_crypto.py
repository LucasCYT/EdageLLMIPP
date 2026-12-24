"""Pure-Python cryptographic primitives for NXP MIFARE DESFire EV3 (AN12343 EV2 Secure Messaging).

Implements AES-128 ECB/CBC, RFC 4493 AES-CMAC, ISO 9797-1 Method 2 padding (always-pad rule
for EV2 FULL mode), and EV2 session key derivation (SV1/SV2) using `cryptography`.
"""

from __future__ import annotations

from dataclasses import dataclass

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.cmac import CMAC


def aes_ecb_encrypt(key: bytes, data: bytes) -> bytes:
    cipher = Cipher(algorithms.AES(key), modes.ECB())
    enc = cipher.encryptor()
    return enc.update(data) + enc.finalize()


def aes_cbc_encrypt(key: bytes, iv: bytes, data: bytes) -> bytes:
    cipher = Cipher(algorithms.AES(key), modes.CBC(iv))
    enc = cipher.encryptor()
    return enc.update(data) + enc.finalize()


def aes_cbc_decrypt(key: bytes, iv: bytes, data: bytes) -> bytes:
    cipher = Cipher(algorithms.AES(key), modes.CBC(iv))
    dec = cipher.decryptor()
    return dec.update(data) + dec.finalize()


def aes_cmac(key: bytes, data: bytes) -> bytes:
    c = CMAC(algorithms.AES(key))
    c.update(data)
    return c.finalize()


def truncate_ev2_mac(full_cmac: bytes) -> bytes:
    """DESFire EV2 truncated CMAC: extract odd-indexed bytes (1, 3, 5, ..., 15)."""
    if len(full_cmac) != 16:
        raise ValueError(f"Expected 16-byte CMAC, got {len(full_cmac)}")
    return bytes(full_cmac[2 * i + 1] for i in range(8))


def pad80_always(data: bytes, block_size: int = 16) -> bytes:
    """ISO 9797-1 Method 2 padding that ALWAYS appends 0x80 and zero-pads to a full block."""
    rem = (len(data) + 1) % block_size
    pad_zeros = (block_size - rem) % block_size
    return data + b"\x80" + (b"\x00" * pad_zeros)


def unpad80(data: bytes) -> bytes:
    """Remove ISO 9797-1 Method 2 padding (`80 00 ...`) from decrypted EV2 FULL payload."""
    idx = len(data) - 1
    while idx >= 0 and data[idx] == 0x00:
        idx -= 1
    if idx < 0 or data[idx] != 0x80:
        raise ValueError("Invalid ISO 9797-1 Method 2 padding in EV2 response.")
    return data[:idx]


def rotl1(data: bytes) -> bytes:
    """Left-rotate a byte string by 1 byte."""
    return data[1:] + data[:1]


def xor_bytes(a: bytes, b: bytes) -> bytes:
    return bytes(x ^ y for x, y in zip(a, b, strict=True))


@dataclass
class Ev2Session:
    """Active DESFire EV2 Secure Messaging session state (TI, CmdCtr, KSesAuthENC, KSesAuthMAC)."""

    key_no: int
    ti: bytes
    k_enc: bytes
    k_mac: bytes
    cmd_ctr: int = 0

    @classmethod
    def derive(
        cls,
        *,
        key_no: int,
        app_key: bytes,
        rnd_a: bytes,
        rnd_b: bytes,
        ti: bytes,
    ) -> Ev2Session:
        """Derive KSesAuthENC (SV1) and KSesAuthMAC (SV2) per NXP AN12343."""
        tail = (
            rnd_a[0:2]
            + xor_bytes(rnd_a[2:8], rnd_b[0:6])
            + rnd_b[6:16]
            + rnd_a[8:16]
        )
        sv1 = bytes((0xA5, 0x5A, 0x00, 0x01, 0x00, 0x80)) + tail
        sv2 = bytes((0x5A, 0xA5, 0x00, 0x01, 0x00, 0x80)) + tail
        return cls(
            key_no=key_no,
            ti=ti,
            k_enc=aes_cmac(app_key, sv1),
            k_mac=aes_cmac(app_key, sv2),
            cmd_ctr=0,
        )

    def ctr_le16(self) -> bytes:
        return self.cmd_ctr.to_bytes(2, "little")

    def mac_t(self, data: bytes) -> bytes:
        return truncate_ev2_mac(aes_cmac(self.k_mac, data))

    def encrypt_cmd_data(self, plain: bytes) -> bytes:
        iv = aes_ecb_encrypt(self.k_enc, b"\xa5\x5a" + self.ti + self.ctr_le16() + b"\x00" * 8)
        return aes_cbc_encrypt(self.k_enc, iv, pad80_always(plain, 16))

    def decrypt_resp_data(self, enc: bytes) -> bytes:
        iv = aes_ecb_encrypt(self.k_enc, b"\x5a\xa5" + self.ti + self.ctr_le16() + b"\x00" * 8)
        return unpad80(aes_cbc_decrypt(self.k_enc, iv, enc))
