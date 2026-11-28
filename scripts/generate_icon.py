"""Generate a clean multi-size Windows .ico icon (pure Python stdlib, zero Pillow)."""

from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path


def _make_png_rgba(size: int) -> bytes:
    """Render a dark shield + neon cyan/emerald acoustic waveform as RGBA PNG."""
    cx = (size - 1) / 2.0
    cy = (size - 1) / 2.0
    rows = bytearray()

    for y in range(size):
        rows.append(0)  # PNG filter type 0 (None)
        ny = (y - cy) / (size * 0.46)
        for x in range(size):
            nx = (x - cx) / (size * 0.44)

            # Shield silhouette: rounded top, tapering bottom point
            top_ok = ny >= -0.92
            width_at_y = 0.92 if ny < 0.05 else max(0.0, 0.92 * (1.0 - ((ny - 0.05) / 0.95) ** 1.35))
            inside_shield = top_ok and ny <= 0.98 and abs(nx) <= width_at_y

            if not inside_shield:
                rows.extend((0, 0, 0, 0))
                continue

            border_dist = min(width_at_y - abs(nx), ny - (-0.92), 0.98 - ny)
            # Anonymized waveform bars across center of shield
            bar_env = math.exp(-3.2 * (nx * nx)) * (0.42 + 0.22 * math.cos(nx * 13.0))
            wave_dist = abs(ny + 0.04)

            if wave_dist <= bar_env * 0.55 and abs(nx) < 0.68:
                # Bright emerald-cyan waveform
                rows.extend((16, 215, 165, 255))
            elif border_dist < 0.11:
                # Sky-blue shield rim
                rows.extend((56, 189, 248, 255))
            else:
                # Deep slate shield body
                rows.extend((15, 23, 42, 255))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(rows), level=9)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", idat)
        + chunk(b"IEND", b"")
    )


def build_ico(out_path: Path) -> None:
    sizes = [16, 32, 48, 64, 256]
    png_blobs = [_make_png_rgba(s) for s in sizes]

    header = struct.pack("<HHH", 0, 1, len(sizes))
    offset = 6 + 16 * len(sizes)
    entries = bytearray()
    for s, blob in zip(sizes, png_blobs):
        dim_byte = 0 if s >= 256 else s
        entries.extend(
            struct.pack(
                "<BBBBHHII",
                dim_byte,
                dim_byte,
                0,
                0,
                1,
                32,
                len(blob),
                offset,
            )
        )
        offset += len(blob)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + bytes(entries) + b"".join(png_blobs))


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "assets" / "voxshield.ico"
    build_ico(target)
    print(f"Generated icon: {target} ({target.stat().st_size} bytes)")
