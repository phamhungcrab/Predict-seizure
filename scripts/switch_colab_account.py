#!/usr/bin/env python
"""Interactive helper for the operator to switch the active Google Colab compute account
while preserving the primary 30 TB Google Drive (`EEG_Research/`) OAuth slot in OS Keyring.

Usage (run by the user in their own local PowerShell / terminal — NEVER paste codes in chat):
    python scripts/switch_colab_account.py
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import colab_cli.auth as ca
import keyring


def main() -> int:
    primary = keyring.get_password(ca.KEYRING_SERVICE_NAME, "oauth_token_drive_primary")
    current = keyring.get_password(ca.KEYRING_SERVICE_NAME, ca.KEYRING_USERNAME)

    if not primary and current:
        keyring.set_password(ca.KEYRING_SERVICE_NAME, "oauth_token_drive_primary", current)
        print("[OK] Backed up primary Google Drive keyring slot ('oauth_token_drive_primary').")
    elif primary:
        print("[OK] Primary 30 TB Google Drive keyring slot ('oauth_token_drive_primary') is preserved.")
    else:
        print("[INFO] No prior Drive keyring slot found; new login will serve both Colab and Drive.")

    if current:
        keyring.delete_password(ca.KEYRING_SERVICE_NAME, ca.KEYRING_USERNAME)
        print("[OK] Cleared active Colab compute slot ('oauth_token'). Launching browser consent flow...\n")

    colab_exe = Path(sys.executable).with_name("colab.exe" if sys.platform == "win32" else "colab")
    cmd = [str(colab_exe), "--auth=oauth2", "usage"] if colab_exe.is_file() else [sys.executable, "-m", "colab_cli", "--auth=oauth2", "usage"]
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
