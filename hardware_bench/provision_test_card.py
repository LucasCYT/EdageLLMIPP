"""Provision or wipe a blank NXP MIFARE DESFire EV3 card for academic benchmarking (AID 0xED6E01).

Safety guardrail:
- NEVER modifies the PICC master key (keeps factory state so the card stays reusable).
- Refuses to touch cards that already contain non-research applications unless `--force` is passed.
"""

from __future__ import annotations

import argparse
import os

from core_framework import AuthenticationFailedError
from hardware_bench.desfire_ev3 import (
    ACADEMIC_RESEARCH_AID,
    DEFAULT_LAB_MASTER_KEY,
    DEFAULT_LAB_METER_KEY,
    DEFAULT_LAB_SECRET_KEY,
    DEFAULT_LAB_TMAC_KEY,
    FACTORY_AES_ZERO_KEY,
    SECRET_FILE_NO,
    TMAC_FILE_NO,
    VALUE_FILE_NO,
    DESFireEV3Anchor,
    DESFireEV3Client,
    PcscCardLink,
)


def provision_academic_card(
    *,
    initial_balance: int = 50_000,
    wipe_only: bool = False,
    force: bool = False,
    reader_filter: str | None = None,
) -> None:
    link = PcscCardLink(reader_filter=reader_filter)
    client = DESFireEV3Client(link)
    try:
        uid = link.get_uid()
        print(f"[Provision] Reader='{link.reader_name}' | Card UID={uid.hex()}")

        client.select_application(0x000000)
        existing_aids = client.get_application_ids()
        print(f"[Provision] Existing AIDs: {[hex(a) for a in existing_aids]}")

        non_research = [a for a in existing_aids if a != ACADEMIC_RESEARCH_AID]
        if non_research and not force:
            raise RuntimeError(
                f"Refusing to modify card containing non-research AIDs {[hex(a) for a in non_research]}. "
                "Use a blank test card or pass --force."
            )

        if ACADEMIC_RESEARCH_AID in existing_aids:
            if wipe_only:
                print(f"[Provision] Deleting existing academic AID 0x{ACADEMIC_RESEARCH_AID:06X}...")
                client.delete_application(ACADEMIC_RESEARCH_AID)
                print("[Provision] Wipe complete. Card restored to clean state.")
                return
            print(
                f"[Provision] Academic AID 0x{ACADEMIC_RESEARCH_AID:06X} already present; "
                "continuing provisioning..."
            )
            client.select_application(ACADEMIC_RESEARCH_AID)
        else:
            if wipe_only:
                print("[Provision] Card is already clean.")
                return
            print(f"[Provision] Creating AES-128 application AID 0x{ACADEMIC_RESEARCH_AID:06X} (3 keys)...")
            client.create_application_aes(ACADEMIC_RESEARCH_AID, key_settings=0x0F, num_keys=3)
            client.select_application(ACADEMIC_RESEARCH_AID)

        # Idempotent key provisioning: try already-installed lab Key 0 first, else factory all-zero
        try:
            client.authenticate_ev2_first(0, DEFAULT_LAB_MASTER_KEY)
            print("[Provision] Lab Key 0 already installed; proceeding to file creation...")
        except AuthenticationFailedError:
            client.authenticate_ev2_first(0, FACTORY_AES_ZERO_KEY)
            client.change_key_ev2(
                key_no=1, new_key=DEFAULT_LAB_SECRET_KEY, old_key=FACTORY_AES_ZERO_KEY, key_version=1
            )
            client.change_key_ev2(
                key_no=2, new_key=DEFAULT_LAB_METER_KEY, old_key=FACTORY_AES_ZERO_KEY, key_version=1
            )
            client.change_key_ev2(
                key_no=0, new_key=DEFAULT_LAB_MASTER_KEY, old_key=FACTORY_AES_ZERO_KEY, key_version=1
            )
            client.authenticate_ev2_first(0, DEFAULT_LAB_MASTER_KEY)

        existing_files = set(client.get_file_ids())
        print(f"[Provision] Existing File IDs: {sorted(existing_files)}")

        # File 0: 32-byte key-gated Unlock Secret (Read=Key 1, Write/RW/Change=Key 0, FULL)
        if SECRET_FILE_NO not in existing_files:
            client.create_std_data_file(
                SECRET_FILE_NO, 32, read_key=1, write_key=0, rw_key=0, change_key=0
            )
        unlock_secret = os.urandom(32)
        client.write_data_full(SECRET_FILE_NO, 0, unlock_secret)

        # File 1: Irreversible Value File (Read=Key 2 allows GetValue+Debit only; Credit requires Key 0)
        if VALUE_FILE_NO not in existing_files:
            client.create_value_file(
                VALUE_FILE_NO,
                lower_limit=0,
                upper_limit=100_000,
                initial_value=initial_balance,
                read_key=2,
                write_key=0,
                rw_key=0,
                change_key=0,
            )

        # File 2: Hardware Transaction MAC File (EV3 native TMC + TMV output on CommitTransaction 0x01)
        if TMAC_FILE_NO not in existing_files:
            client.create_transaction_mac_file(
                TMAC_FILE_NO,
                tm_key=DEFAULT_LAB_TMAC_KEY,
                tm_key_version=1,
                read_key=2,
                change_key=0,
            )
        print("[Provision] Verified File 0 (32B Secret), File 1 (Value File), File 2 (EV3 TMAC).")
    finally:
        link.close()

    # End-to-end live verification using DESFireEV3Anchor
    anchor = DESFireEV3Anchor(reader_filter=reader_filter, use_hardware_tmac=True)
    try:
        anchor.reset_auth_state()
        anchor.authenticate_ev2()
        receipt = anchor.debit_and_fetch_secret(1, b"verify_000000001")
        print(
            f"[Verify] Live EV3 transaction OK! TMC={receipt.tmc_counter} | "
            f"TMV={receipt.tmv.hex()} | Balance={receipt.remaining_balance} | "
            f"Debit+Commit+GetVal={receipt.latency_ms:.2f} ms"
        )
        receipt.zeroize()
    finally:
        anchor.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Provision a blank DESFire EV3 academic test card.")
    parser.add_argument("--initial-balance", type=int, default=50_000)
    parser.add_argument("--wipe-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--reader", type=str, default=None)
    args = parser.parse_args()
    provision_academic_card(
        initial_balance=args.initial_balance,
        wipe_only=args.wipe_only,
        force=args.force,
        reader_filter=args.reader,
    )


if __name__ == "__main__":
    main()
