#!/usr/bin/env python3


from __future__ import annotations

import argparse
from functools import partial
import sys
import json
from pathlib import Path

from ugkp_particle_restart import (
    iter_restart_chunks,
    read_eddy_history,
    restart_precision,
    write_ugkp_restart,
)


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "restart"))
from particle_refinement import refine_restart as _refine_restart


def refine_restart(
    source: Path,
    output: Path,
    cells: set[int],
    factor: int,
    seed: int,
    chunk_particles: int = 262144,
    manifest_path: Path | None = None,
    properties_path: Path | None = None,
    capacity_reserve_fraction: float = 0.05,
    capacity_reserve_minimum: int = 100000,
    tolerance: float = 5.0e-13,
) -> dict[str, object]:
    precision = restart_precision(source)
    _, serials = read_eddy_history(source)
    return _refine_restart(
        source, output, cells, factor, seed,
        chunk_particles, manifest_path, properties_path,
        capacity_reserve_fraction, capacity_reserve_minimum, tolerance,
        reader=iter_restart_chunks,
        writer=partial(write_ugkp_restart, precision=precision, eddy_serials=serials),
        injection_id_base=2**31 if serials is not None else None,
        output_marker=precision,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cell", type=int, action="append", required=True)
    parser.add_argument("--factor", type=int, required=True)
    parser.add_argument("--seed", type=int, default=30020260811)
    parser.add_argument("--chunk-particles", type=int, default=262144)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--properties", type=Path)
    parser.add_argument("--capacity-reserve-fraction", type=float, default=0.05)
    parser.add_argument("--capacity-reserve-minimum", type=int, default=100000)
    parser.add_argument("--tolerance", type=float, default=5.0e-13)
    args = parser.parse_args()
    manifest = refine_restart(
        args.source,
        args.output,
        set(args.cell),
        args.factor,
        args.seed,
        args.chunk_particles,
        args.manifest,
        args.properties,
        args.capacity_reserve_fraction,
        args.capacity_reserve_minimum,
        args.tolerance,
    )
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, OverflowError) as error:
        raise SystemExit(f"Error: {error}") from None
