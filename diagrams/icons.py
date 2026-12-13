"""Icon PNG generator for the Genesis diagrams (no extra dependencies)."""
from __future__ import annotations

import struct
import zlib
from pathlib import Path


def _encode_png(filepath: Path, w: int, h: int, pixels: bytearray) -> None:
    raw_rows = b"".join(
        b"\x00" + bytes(pixels[y * w * 4 : (y + 1) * w * 4]) for y in range(h)
    )

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack("!I", len(data))
            + tag
            + data
            + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    filepath.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack("!IIBBBBB", w, h, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw_rows))
        + chunk(b"IEND", b"")
    )


def create_stick_figure_png(filepath: Path) -> None:
    """48x64 transparent stick figure for human actors."""
    w, h = 48, 64
    pixels = bytearray(w * h * 4)

    def set_px(x: int, y: int, r: int, g: int, b: int, a: int = 255) -> None:
        if 0 <= x < w and 0 <= y < h:
            idx = (y * w + x) * 4
            pixels[idx : idx + 4] = bytes([r, g, b, a])

    def draw_line(x0: int, y0: int, x1: int, y1: int) -> None:
        dx, dy = abs(x1 - x0), abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        while True:
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    set_px(x0 + ox, y0 + oy, 51, 65, 85)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy

    cx, cy, radius = 24, 14, 8
    for y in range(h):
        for x in range(w):
            dist = ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5
            if radius - 1.3 <= dist <= radius + 1.3:
                set_px(x, y, 51, 65, 85)
    draw_line(24, 22, 24, 42)
    draw_line(11, 29, 37, 29)
    draw_line(24, 42, 13, 58)
    draw_line(24, 42, 35, 58)
    _encode_png(filepath, w, h, pixels)


def create_genesis_blob_png(filepath: Path) -> None:
    """48x64 transparent slime-blob icon for Genesis, the digital organism."""
    w, h = 48, 64
    body, dark, eye = (38, 166, 91, 255), (20, 90, 45, 255), (16, 26, 20, 255)
    pixels = bytearray(w * h * 4)

    def set_px(x: int, y: int, color: tuple) -> None:
        if 0 <= x < w and 0 <= y < h:
            idx = (y * w + x) * 4
            pixels[idx : idx + 4] = bytes(color)

    for y in range(h):
        for x in range(w):
            dx, dy = (x - 24) / 21.0, (y - 33) / 24.0
            dist = (dx * dx + dy * dy) ** 0.5
            if dist <= 1.0:
                set_px(x, y, dark if dist >= 0.88 else body)
    # two eyes and a tiny smile
    for ex, ey in ((16, 26), (32, 26)):
        for y in range(ey - 3, ey + 4):
            for x in range(ex - 3, ex + 4):
                if (x - ex) ** 2 + (y - ey) ** 2 <= 6:
                    set_px(x, y, (255, 255, 255, 255))
        for y in range(ey - 2, ey + 3):
            for x in range(ex - 2, ex + 3):
                if (x - ex) ** 2 + (y - ey) ** 2 <= 2.5:
                    set_px(x, y, eye)
    for x in range(19, 30):
        set_px(x, 38, eye)
    set_px(18, 37, eye)
    set_px(30, 37, eye)
    _encode_png(filepath, w, h, pixels)



def create_system_box_png(filepath: Path) -> None:
    """48x64 transparent gear-box icon for external stores."""
    w, h = 48, 64
    pixels = bytearray(w * h * 4)

    def set_px(x: int, y: int, r: int, g: int, b: int, a: int = 255) -> None:
        if 0 <= x < w and 0 <= y < h:
            idx = (y * w + x) * 4
            pixels[idx : idx + 4] = bytes([r, g, b, a])

    def draw_line(x0: int, y0: int, x1: int, y1: int) -> None:
        dx, dy = abs(x1 - x0), abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        while True:
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    set_px(x0 + ox, y0 + oy, 51, 65, 85)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy

    draw_line(10, 16, 38, 16)
    draw_line(38, 16, 38, 48)
    draw_line(38, 48, 10, 48)
    draw_line(10, 48, 10, 16)
    draw_line(16, 26, 32, 26)
    draw_line(16, 34, 32, 34)
    draw_line(16, 42, 26, 42)
    _encode_png(filepath, w, h, pixels)
