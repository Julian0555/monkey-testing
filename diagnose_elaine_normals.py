#!/usr/bin/env python3
"""Validate Elaine's uncompressed Version-1 normals against mesh geometry.

Usage:
    python diagnose_elaine_normals.py sk03_elaine.d3dmesh
    python diagnose_elaine_normals.py sk03_elaine.d3dmesh --csv elaine_normals.csv

The offsets and record layout are checked against the supplied Elaine sample.
"""
from __future__ import annotations

import argparse
import csv
import math
import struct
from pathlib import Path

FACE_RECORD = 0x24A4
POSITION_RECORD = 0x72F0


def u16(data: bytes, off: int) -> int:
    return struct.unpack_from("<H", data, off)[0]


def u32(data: bytes, off: int) -> int:
    return struct.unpack_from("<I", data, off)[0]


def read_bits_lsb(data: bytes, bit: int, width: int) -> int:
    value = 0
    for j in range(width):
        value |= ((data[(bit + j) >> 3] >> ((bit + j) & 7)) & 1) << j
    return value


def decode_faces(data: bytes) -> tuple[list[int], int]:
    off = FACE_RECORD
    if data[off:off + 2] != b"\x30\x65":
        raise ValueError(f"Face marker mismatch at 0x{off:X}")
    count = u32(data, off + 5)
    first = u16(data, off + 13)
    size = u32(data, off + 15)
    payload = data[off + 19:off + 19 + size]
    if len(payload) != size:
        raise ValueError("Truncated face payload")

    indices = [first]
    current = first
    bit = 0
    while len(indices) < count:
        if bit + 11 > len(payload) * 8:
            raise ValueError("Face stream ended before declared index count")
        width = read_bits_lsb(payload, bit, 4)
        bit += 4
        run = read_bits_lsb(payload, bit, 7)
        bit += 7
        if run == 0:
            raise ValueError("Zero-length face-index run")
        for _ in range(run):
            if len(indices) >= count:
                break
            if bit + 1 + width > len(payload) * 8:
                raise ValueError("Truncated face-index delta")
            negative = read_bits_lsb(payload, bit, 1)
            bit += 1
            magnitude = read_bits_lsb(payload, bit, width)
            bit += width
            current = (current + (-magnitude if negative else magnitude)) & 0xFFFF
            indices.append(current)
    return indices, bit


def unit(v):
    length = math.sqrt(sum(x * x for x in v))
    return tuple(x / length for x in v) if length else (0.0, 0.0, 0.0)


def geometry_normals(positions, indices):
    sums = [[0.0, 0.0, 0.0] for _ in positions]
    degenerate = 0
    for i in range(0, len(indices), 3):
        ia, ib, ic = indices[i:i + 3]
        a, b, c = positions[ia], positions[ib], positions[ic]
        ab = [b[k] - a[k] for k in range(3)]
        ac = [c[k] - a[k] for k in range(3)]
        cross = (
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        )
        if sum(x * x for x in cross) < 1e-24:
            degenerate += 1
        for vertex in (ia, ib, ic):
            for axis in range(3):
                sums[vertex][axis] += cross[axis]
    return [unit(v) for v in sums], degenerate


def summarize(stored, geometric, used):
    dots = [
        sum(stored[i][k] * geometric[i][k] for k in range(3))
        for i in used
    ]
    return {
        "count": len(dots),
        "mean_dot": sum(dots) / len(dots),
        "mean_abs_dot": sum(abs(x) for x in dots) / len(dots),
        "positive": sum(x > 0 for x in dots),
        "negative": sum(x < 0 for x in dots),
        "near_perfect": sum(x >= 0.99 for x in dots),
        "poor_or_opposed": sum(x < 0.5 for x in dots),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    data = args.mesh.read_bytes()

    off = POSITION_RECORD
    count, stride, kind, flags = (
        u32(data, off), u32(data, off + 4), u32(data, off + 8), u32(data, off + 12)
    )
    if (stride, kind, flags) != (12, 1, 0):
        raise ValueError(f"Unexpected position record: {(count, stride, kind, flags)}")
    pos_start = off + 16
    positions = [
        struct.unpack_from("<3f", data, pos_start + i * stride)
        for i in range(count)
    ]

    normal_record = pos_start + count * stride
    normal_header = (
        u32(data, normal_record), u32(data, normal_record + 4),
        u32(data, normal_record + 8), u32(data, normal_record + 12),
    )
    if normal_header != (count, 12, 2, 0):
        raise ValueError(
            f"Expected uncompressed type-2 normals {(count, 12, 2, 0)}, "
            f"found {normal_header} at 0x{normal_record:X}"
        )
    normal_start = normal_record + 16
    stored = [
        struct.unpack_from("<3f", data, normal_start + i * 12)
        for i in range(count)
    ]
    indices, bits_used = decode_faces(data)
    if len(indices) % 3 or max(indices) >= count:
        raise ValueError("Invalid triangle index data")

    geometric, degenerate = geometry_normals(positions, indices)
    used = sorted(set(indices))
    lengths = [math.sqrt(sum(x * x for x in stored[i])) for i in range(count)]
    all_stats = summarize(stored, geometric, range(count))
    used_stats = summarize(stored, geometric, used)

    print(f"File: {args.mesh} ({len(data):,} bytes)")
    print(f"Positions: {count:,} at 0x{off:X}; data 0x{pos_start:X}")
    print(f"Normal record: 0x{normal_record:X}; data 0x{normal_start:X}")
    print(f"Normal header: count/stride/type/flags = {normal_header}")
    print(f"Face indices: {len(indices):,}; triangles: {len(indices)//3:,}")
    print(f"Unique referenced vertices: {len(used):,}; index range: {min(indices)}..{max(indices)}")
    print(f"Face decoder consumed {bits_used:,} bits; degenerate triangles: {degenerate}")
    print(f"Stored normal length range: {min(lengths):.9f} .. {max(lengths):.9f}")
    for label, stats in (("All vertices", all_stats), ("Referenced vertices", used_stats)):
        print(f"\n{label} ({stats['count']:,}):")
        print(f"  Mean dot: {stats['mean_dot']:.6f}")
        print(f"  Mean |dot|: {stats['mean_abs_dot']:.6f}")
        print(f"  Same direction: {stats['positive']:,}; opposite: {stats['negative']:,}")
        print(f"  Dot >= 0.99: {stats['near_perfect']:,}")
        print(f"  Dot < 0.5: {stats['poor_or_opposed']:,}")

    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "vertex", "referenced", "position_x", "position_y", "position_z",
                "stored_x", "stored_y", "stored_z", "stored_length",
                "geometric_x", "geometric_y", "geometric_z", "dot",
            ])
            used_set = set(used)
            for i in range(count):
                dot = sum(stored[i][k] * geometric[i][k] for k in range(3))
                writer.writerow([
                    i, int(i in used_set), *positions[i], *stored[i], lengths[i],
                    *geometric[i], dot,
                ])
        print(f"\nWrote {args.csv}")


if __name__ == "__main__":
    main()
