from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from particle_restart_io import (
    ParticleRestartError,
    binary_chunks,
    read_header,
    payload_size,
    sha256,
    validate_particle_mass,
)


FLOAT_FIELDS = ("px", "py", "pz", "pux", "puy", "puz", "pT", "pTheta", "pd")
WEIGHTED_FLOAT_FIELDS = FLOAT_FIELDS + ("pm",)
INT_FIELDS = ("cell", "status")
UINT_FIELDS = ("rng", "orig_id")
ALL_FIELDS = WEIGHTED_FLOAT_FIELDS + INT_FIELDS + UINT_FIELDS
PRECISIONS = ("FP32", "FP64")

BASE_SPECS = ([(name, "<f8", 1) for name in WEIGHTED_FLOAT_FIELDS]
              + [(name, "<i4", 1) for name in INT_FIELDS]
              + [(name, "<u8", 1) for name in UINT_FIELDS])


def field_specs(precision):
    if precision not in PRECISIONS:
        raise ParticleRestartError(f"expected FP32 or FP64 particle header, got {precision!r}")
    return BASE_SPECS + ([("pHeatRemainder", "<f8", 1)] if precision == "FP32" else [])


def restart_precision(path: Path) -> str:
    with Path(path).open("rb") as stream:
        precision, _, _ = read_header(stream, path)
    field_specs(precision)
    return precision


def _validate_chunk(chunk, names, path):
    missing = [name for name in names if name not in chunk]
    if missing:
        raise ParticleRestartError(f"{path}: missing particle fields {', '.join(missing)}")
    if len({len(chunk[name]) for name in names}) != 1:
        raise ParticleRestartError(f"{path}: particle fields have inconsistent lengths")
    validate_particle_mass(chunk["pm"], path)


EDDY_HEADER = struct.Struct("<QQQ")
EDDY_TAG = 0x314445504B475555


def _check_eddy_serials(serials, path):
    if serials.ndim != 1 or len(serials) > 2**24 or np.any(serials > 2**40 - 2**31):
        raise ParticleRestartError(f"{path}: invalid particle injection sequences")


def _check_eddy_clocks(clocks, path):
    if clocks.ndim != 1 or not np.all((clocks >= 0) & (clocks < float(2**64))):
        raise ParticleRestartError(f"{path}: invalid particle eddy clocks")


def read_eddy_history(path: Path):
    with Path(path).open("rb") as stream:
        precision, total, bound = read_header(stream, path)
        stride = sum(np.dtype(dtype).itemsize * width for _, dtype, width in field_specs(precision))
        if not bound or bound < 1:
            raise ParticleRestartError(f"{path}: missing particle chunk bound")
        remaining = total
        while remaining:
            raw = stream.read(4)
            if len(raw) != 4:
                raise ParticleRestartError(f"{path}: truncated particle chunk count")
            count, = struct.unpack("<I", raw)
            if not 0 < count <= min(remaining, bound):
                raise ParticleRestartError(f"{path}: invalid particle chunk size")
            stream.seek(count * stride, os.SEEK_CUR)
            remaining -= count
        if payload_size(stream) == 0:
            return None, None
        raw = stream.read(EDDY_HEADER.size)
        if len(raw) != EDDY_HEADER.size:
            raise ParticleRestartError(f"{path}: incomplete particle payload or eddy history")
        tag, count, sources = EDDY_HEADER.unpack(raw)
        if tag != EDDY_TAG or count not in (0, total) or sources > 2**24 or payload_size(stream) != 8*(count + sources):
            raise ParticleRestartError(f"{path}: invalid particle eddy history header or size")
        clocks = (np.memmap(stream, mode="r", dtype="<f8", offset=stream.tell(), shape=(count,))
                  if count else np.empty(0, dtype="<f8"))
        stream.seek(-8 * sources, os.SEEK_END)
        serials = np.fromfile(stream, dtype="<u8", count=sources)
        _check_eddy_serials(serials, path)
        _check_eddy_clocks(clocks, path)
        return clocks if count else None, serials


def iter_restart_chunks(path: Path) -> Iterator[dict[str, np.ndarray]]:
    path = Path(path)
    clocks, serials = read_eddy_history(path)
    offset = 0
    with path.open("rb") as stream:
        precision, total, bound = read_header(stream, path)
        specs = field_specs(precision)
        if bound is None or bound < 1:
            raise ParticleRestartError(f"{path}: missing particle chunk bound")
        for chunk in binary_chunks(stream, path, total, specs, allow_trailer=serials is not None):
            if len(chunk["pm"]) > bound:
                raise ParticleRestartError(f"{path}: particle chunk exceeds the declared bound")
            validate_particle_mass(chunk["pm"], path)
            if clocks is not None:
                end = offset + len(chunk["pm"])
                chunk["eddy_clock"] = clocks[offset:end]
                offset = end
            yield chunk


def write_ugkp_restart(
    path: Path,
    chunks: Iterable[dict[str, np.ndarray]],
    total_particles: int,
    chunk_particles: int,
    precision: str,
    *,
    eddy_serials: np.ndarray | None = None,
) -> None:
    path = Path(path)
    specs = field_specs(precision)
    names = [name for name, _, _ in specs]
    if total_particles < 0:
        raise ValueError("total particle count must be non-negative")
    if chunk_particles < 1 or chunk_particles > 0xFFFFFFFF:
        raise ValueError("invalid output chunk size")
    clocks = None
    if eddy_serials is not None:
        eddy_serials = np.asarray(eddy_serials, dtype="<u8")
        _check_eddy_serials(eddy_serials, path)
    has_clocks = None
    emitted = 0
    with path.open("xb") as stream:
        stream.write(f"{precision} {total_particles} {chunk_particles}\n".encode("ascii"))
        for input_chunk in chunks:
            if has_clocks is None:
                has_clocks = "eddy_clock" in input_chunk
                if has_clocks:
                    if eddy_serials is None:
                        raise ParticleRestartError(f"{path}: writing eddy clocks requires injection sequences")
                    clocks = np.empty(total_particles, dtype="<f8")
                    names.append("eddy_clock")
            elif has_clocks != ("eddy_clock" in input_chunk):
                raise ParticleRestartError(f"{path}: inconsistent particle eddy clock fields")
            _validate_chunk(input_chunk, names, path)
            input_count = len(input_chunk["pm"])
            if clocks is not None:
                _check_eddy_clocks(input_chunk["eddy_clock"], path)
                clocks[emitted:emitted + input_count] = input_chunk["eddy_clock"]
            for start in range(0, input_count, chunk_particles):
                count = min(chunk_particles, input_count - start)
                stream.write(struct.pack("<I", count))
                stop = start + count
                for name, dtype, _ in specs:
                    np.ascontiguousarray(input_chunk[name][start:stop], dtype=dtype).tofile(stream)
                emitted += count
        if emitted != total_particles:
            raise ValueError(
                f"output declared {total_particles} particles but wrote {emitted}"
            )
        if eddy_serials is not None:
            stream.write(EDDY_HEADER.pack(EDDY_TAG, total_particles if has_clocks else 0, len(eddy_serials)))
            if clocks is not None:
                clocks.tofile(stream)
            eddy_serials.tofile(stream)
        stream.flush()
        os.fsync(stream.fileno())


def collect_restart(path: Path) -> dict[str, np.ndarray]:
    specs = field_specs(restart_precision(path))
    pieces: dict[str, list[np.ndarray]] = {name: [] for name, _, _ in specs}
    for chunk in iter_restart_chunks(path):
        if "eddy_clock" in chunk and "eddy_clock" not in pieces:
            specs = specs + [("eddy_clock", "<f8", 1)]
            pieces["eddy_clock"] = []
        for name in pieces:
            pieces[name].append(chunk[name])
    return {name: np.concatenate(pieces[name]) if pieces[name] else np.empty(0, dtype=dtype)
            for name, dtype, _ in specs}
