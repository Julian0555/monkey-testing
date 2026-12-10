#!/usr/bin/env python3
"""
Independent diagnostic for Tales of Monkey Island PC Version-1 Guybrush normals.

This intentionally does NOT modify the MaxScript importer. It reads the sample
mesh, validates the known record headers, decodes the face-index stream and
both compressed type-2 streams, computes area-weighted geometric vertex
normals, and compares candidate vector conventions.

Usage:
    python diagnose_guybrush_normals.py sk20_guybrush.d3dmesh
    python diagnose_guybrush_normals.py sk20_guybrush.d3dmesh --csv normals.csv

Offsets below are the verified offsets for the checked-in sk20_guybrush sample.
The validation checks fail loudly if the file layout differs.
"""
from __future__ import annotations

import argparse
import csv
import math
import struct
from pathlib import Path

# Verified record offsets in sk20_guybrush.d3dmesh.
FACE_RECORD = 0x25D2
POSITION_RECORD = 0x78C6
TYPE2_RECORDS = (0x180D6, 0x238E7)


def u16(data: bytes, offset: int) -> int:
    return struct.unpack_from("<H", data, offset)[0]


def u32(data: bytes, offset: int) -> int:
    return struct.unpack_from("<I", data, offset)[0]


def f32(data: bytes, offset: int) -> float:
    return struct.unpack_from("<f", data, offset)[0]


def read_bits_lsb(data: bytes, bit_offset: int, width: int) -> int:
    value = 0
    for bit in range(width):
        absolute = bit_offset + bit
        value |= ((data[absolute >> 3] >> (absolute & 7)) & 1) << bit
    return value


def validate_record(data: bytes, offset: int, count: int, stride: int, kind: int) -> None:
    actual = (u32(data, offset), u32(data, offset + 4), u32(data, offset + 8))
    expected = (count, stride, kind)
    if actual != expected:
        raise ValueError(
            f"Record at 0x{offset:X}: expected count/stride/type {expected}, got {actual}"
        )


def decode_faces(data: bytes) -> list[int]:
    off = FACE_RECORD
    if data[off:off + 2] != b"\x30\x65":
        raise ValueError(f"Face marker mismatch at 0x{off:X}")
    count = u32(data, off + 5)
    first_index = u16(data, off + 13)
    compressed_size = u32(data, off + 15)
    start = off + 19
    payload = data[start:start + compressed_size]
    if len(payload) != compressed_size:
        raise ValueError("Truncated face-index payload")

    bit = 0
    indices = [first_index]
    current = first_index
    while len(indices) < count:
        if bit + 11 > len(payload) * 8:
            raise ValueError("Face-index stream ended before the declared index count")
        width = read_bits_lsb(payload, bit, 4)
        bit += 4
        run_length = read_bits_lsb(payload, bit, 7)
        bit += 7
        if run_length == 0:
            raise ValueError("Zero-length face-index run before completion")
        for _ in range(run_length):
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

    if len(indices) != count:
        raise ValueError(f"Decoded {len(indices)} indices, expected {count}")
    return indices


def read_positions(data: bytes) -> list[tuple[float, float, float]]:
    off = POSITION_RECORD
    count, stride, kind, flags = (
        u32(data, off), u32(data, off + 4), u32(data, off + 8), u32(data, off + 12)
    )
    if (stride, kind, flags) != (12, 1, 0):
        raise ValueError(f"Unexpected position record fields: {(stride, kind, flags)}")
    start = off + 16
    if start + count * stride > len(data):
        raise ValueError("Position payload extends beyond end of file")
    return [
        struct.unpack_from("<3f", data, start + i * stride)
        for i in range(count)
    ]


def decode_type2(data: bytes, record_offset: int, expected_count: int):
    # Each vertex-buffer record has a 16-byte record header, followed by the
    # type-2 codec header (24 bytes) and its compressed bit payload.
    record_count, stride, kind, flags = (
        u32(data, record_offset), u32(data, record_offset + 4),
        u32(data, record_offset + 8), u32(data, record_offset + 12)
    )
    if (record_count, stride, kind, flags) != (expected_count, 12, 2, 1):
        raise ValueError(
            f"Unexpected type-2 record at 0x{record_offset:X}: "
            f"{(record_count, stride, kind, flags)}"
        )

    off = record_offset + 16
    bounds_bits, phi_width_bits, theta_width_bits, run_length_bits = data[off:off + 4]
    min_bound, max_bound, phi, theta = struct.unpack_from("<4f", data, off + 4)
    payload_size = u32(data, off + 20)
    payload_start = off + 24
    payload = data[payload_start:payload_start + payload_size]
    if len(payload) != payload_size:
        raise ValueError(f"Truncated type-2 payload at 0x{record_offset:X}")
    if max(bounds_bits, phi_width_bits, theta_width_bits, run_length_bits) > 24:
        raise ValueError("Implausible type-2 header bit width")

    def spherical(p: float, t: float):
        st = math.sin(t)
        return (st * math.cos(p), st * math.sin(p), math.cos(t))

    vectors = [spherical(phi, theta)]  # Vertex zero is stored explicitly in the header.
    last_phi, last_theta = phi, theta
    bit = 0
    total_bits = len(payload) * 8
    while len(vectors) < expected_count:
        if bit + 1 > total_bits:
            raise ValueError(f"Type-2 stream ended at vertex {len(vectors)}")
        bound_flag = read_bits_lsb(payload, bit, 1)
        bit += 1
        if bound_flag:
            if bit + bounds_bits > total_bits:
                raise ValueError("Truncated quantized run bound")
            quantized = read_bits_lsb(payload, bit, bounds_bits)
            bit += bounds_bits
            maximum = (1 << bounds_bits) - 1
            run_bound = min_bound + (max_bound - min_bound) * (
                quantized / maximum if maximum else 0.0
            )
        else:
            if bit + 32 > total_bits:
                raise ValueError("Truncated float run bound")
            raw = read_bits_lsb(payload, bit, 32)
            run_bound = struct.unpack("<f", struct.pack("<I", raw))[0]
            bit += 32

        needed = phi_width_bits + theta_width_bits + run_length_bits
        if bit + needed > total_bits:
            raise ValueError("Truncated type-2 run header")
        phi_bits = read_bits_lsb(payload, bit, phi_width_bits)
        bit += phi_width_bits
        theta_bits = read_bits_lsb(payload, bit, theta_width_bits)
        bit += theta_width_bits
        run_length = read_bits_lsb(payload, bit, run_length_bits)
        bit += run_length_bits
        if run_length == 0:
            raise ValueError("Zero-length type-2 run")

        max_phi = (1 << phi_bits) - 1 if phi_bits else 0
        max_theta = (1 << theta_bits) - 1 if theta_bits else 0
        for _ in range(run_length):
            if len(vectors) >= expected_count:
                break
            needed = 1 + phi_bits + theta_bits
            if bit + needed > total_bits:
                raise ValueError("Truncated per-vertex type-2 data")
            mode = read_bits_lsb(payload, bit, 1)
            bit += 1
            raw_phi = read_bits_lsb(payload, bit, phi_bits)
            bit += phi_bits
            raw_theta = read_bits_lsb(payload, bit, theta_bits)
            bit += theta_bits
            delta_phi = (
                raw_phi / max_phi * (2.0 * run_bound) - run_bound if max_phi else 0.0
            )
            delta_theta = (
                raw_theta / max_theta * (2.0 * run_bound) - run_bound if max_theta else 0.0
            )
            if mode:
                phi += delta_phi
                theta += delta_theta
            else:
                phi = last_phi + delta_phi
                theta = last_theta + delta_theta
            vectors.append(spherical(phi, theta))
            last_phi, last_theta = phi, theta

    return vectors, {
        "record_offset": record_offset,
        "codec_offset": off,
        "header": (bounds_bits, phi_width_bits, theta_width_bits, run_length_bits),
        "min_bound": min_bound,
        "max_bound": max_bound,
        "initial_phi": struct.unpack_from("<f", data, off + 12)[0],
        "initial_theta": struct.unpack_from("<f", data, off + 16)[0],
        "payload_bytes": payload_size,
        "bits_consumed": bit,
        "bits_available": total_bits,
    }


def geometric_normals(positions, indices):
    sums = [[0.0, 0.0, 0.0] for _ in positions]
    if len(indices) % 3:
        raise ValueError("Index count is not divisible by three")
    for i in range(0, len(indices), 3):
        ia, ib, ic = indices[i:i + 3]
        a, b, c = positions[ia], positions[ib], positions[ic]
        ab = tuple(b[k] - a[k] for k in range(3))
        ac = tuple(c[k] - a[k] for k in range(3))
        face = (
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        )
        for index in (ia, ib, ic):
            for axis in range(3):
                sums[index][axis] += face[axis]
    result = []
    for vector in sums:
        length = math.sqrt(sum(x * x for x in vector))
        result.append(tuple(x / length for x in vector) if length else (0.0, 0.0, 0.0))
    return result


def comparison(vectors, geometric):
    permutations = (
        (0, 1, 2), (0, 2, 1), (1, 0, 2),
        (1, 2, 0), (2, 0, 1), (2, 1, 0),
    )
    rows = []
    for permutation in permutations:
        for sign in (1.0, -1.0):
            dots = [
                sum(vectors[i][axis] * geometric[i][permutation[axis]] * sign
                    for axis in range(3))
                for i in range(len(vectors))
            ]
            rows.append({
                "permutation": permutation,
                "sign": int(sign),
                "mean_dot": sum(dots) / len(dots),
                "mean_abs_dot": sum(abs(x) for x in dots) / len(dots),
                "positive": sum(x > 0 for x in dots),
                "negative": sum(x < 0 for x in dots),
            })
    return sorted(rows, key=lambda row: row["mean_abs_dot"], reverse=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("--csv", type=Path, help="Optional CSV containing decoded vectors")
    args = parser.parse_args()
    data = args.mesh.read_bytes()

    positions = read_positions(data)
    indices = decode_faces(data)
    if min(indices) < 0 or max(indices) >= len(positions):
        raise ValueError("Face index outside position array")
    geometric = geometric_normals(positions, indices)

    print(f"File: {args.mesh} ({len(data):,} bytes)")
    print(f"Positions: {len(positions):,} (record 0x{POSITION_RECORD:X})")
    print(f"Face indices: {len(indices):,}; triangles: {len(indices) // 3:,}")
    print(f"Index range: {min(indices)}..{max(indices)}")
    print(f"Face payload begins at 0x{FACE_RECORD + 19:X}")

    decoded = []
    for number, offset in enumerate(TYPE2_RECORDS, 1):
        vectors, meta = decode_type2(data, offset, len(positions))
        decoded.append(vectors)
        print(f"\nType-2 stream {number}:")
        print(f"  Record: 0x{offset:X}; codec header: 0x{meta['codec_offset']:X}")
        print(f"  Header widths: {meta['header']}")
        print(f"  Bounds: {meta['min_bound']:.9g} .. {meta['max_bound']:.9g}")
        print(f"  Initial angles: phi={meta['initial_phi']:.9g}, theta={meta['initial_theta']:.9g}")
        print(f"  Payload: {meta['payload_bytes']:,} bytes")
        print(f"  Consumed bits: {meta['bits_consumed']:,}/{meta['bits_available']:,}")
        for row in comparison(vectors, geometric)[:3]:
            print(
                f"  Candidate axes {row['permutation']} sign {row['sign']:+d}: "
                f"mean |dot|={row['mean_abs_dot']:.5f}, "
                f"mean dot={row['mean_dot']:.5f}, "
                f"positive={row['positive']}, negative={row['negative']}"
            )

    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "vertex", "geom_x", "geom_y", "geom_z",
                "stream1_x", "stream1_y", "stream1_z",
                "stream2_x", "stream2_y", "stream2_z",
            ])
            for i in range(len(positions)):
                writer.writerow([i, *geometric[i], *decoded[0][i], *decoded[1][i]])
        print(f"\nWrote {args.csv}")


if __name__ == "__main__":
    main()
