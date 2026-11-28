"""Launcher script used as PyInstaller entry point (`VoxShield.exe`)."""

from voxshield.__main__ import run

if __name__ == "__main__":
    raise SystemExit(run())
