"""Module & PyInstaller frozen entry point for VoxShield."""

from __future__ import annotations

import ctypes
import io
import os
import sys


def _prepare_frozen_stdio() -> None:
    """Ensure stdout/stderr exist in PyInstaller `--windowed` (noconsole) builds.

    - Double-clicking `VoxShield.exe` opens the GUI with zero console window.
    - Running `VoxShield.exe devices` / `wav` from PowerShell attaches to the
      parent console when possible and falls back to in-memory StringIO buffers
      so `argparse` or `print()` can never crash on `NoneType.write`.
    """
    if getattr(sys, "frozen", False) and len(sys.argv) > 1 and os.name == "nt":
        try:
            ATTACH_PARENT_PROCESS = -1
            if ctypes.windll.kernel32.AttachConsole(ATTACH_PARENT_PROCESS):
                sys.stdout = open("CONOUT$", "w", encoding="utf-8", errors="replace")
                sys.stderr = open("CONOUT$", "w", encoding="utf-8", errors="replace")
        except Exception:
            pass

    if sys.stdout is None:
        sys.stdout = io.StringIO()
    if sys.stderr is None:
        sys.stderr = io.StringIO()


def run() -> int:
    _prepare_frozen_stdio()
    from voxshield.cli import main

    return main()


if __name__ == "__main__":
    raise SystemExit(run())
