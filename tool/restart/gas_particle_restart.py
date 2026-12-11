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


def iter_restart_chunks(path: Path) -> Iterator[dict[str, np.ndarray]]:
    path = Path(path)
    with path.open("rb") as stream:
        precision, total, bound = read_header(stream, path)
        specs = field_specs(precision)
        if bound is None or bound < 1:
            raise ParticleRestartError(f"{path}: missing particle chunk bound")
        for chunk in binary_chunks(stream, path, total, specs):
            if len(chunk["pm"]) > bound:
                raise ParticleRestartError(f"{path}: particle chunk exceeds the declared bound")
            validate_particle_mass(chunk["pm"], path)
            yield chunk


def write_ugkp_restart(
    path: Path,
    chunks: Iterable[dict[str, np.ndarray]],
    total_particles: int,
    chunk_particles: int,
    precision: str,
) -> None:
    path = Path(path)
    specs = field_specs(precision)
    names = [name for name, _, _ in specs]
    if total_particles < 0:
        raise ValueError("total particle count must be non-negative")
    if chunk_particles < 1 or chunk_particles > 0xFFFFFFFF:
        raise ValueError("invalid output chunk size")
    emitted = 0
    with path.open("xb") as stream:
        stream.write(f"{precision} {total_particles} {chunk_particles}\n".encode("ascii"))
        for input_chunk in chunks:
            _validate_chunk(input_chunk, names, path)
            input_count = len(input_chunk["pm"])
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
        stream.flush()
        os.fsync(stream.fileno())


def collect_restart(path: Path) -> dict[str, np.ndarray]:
    specs = field_specs(restart_precision(path))
    pieces: dict[str, list[np.ndarray]] = {name: [] for name, _, _ in specs}
    for chunk in iter_restart_chunks(path):
        for name in pieces:
            pieces[name].append(chunk[name])
    return {name: np.concatenate(pieces[name]) if pieces[name] else np.empty(0, dtype=dtype)
            for name, dtype, _ in specs}
