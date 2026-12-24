#!/usr/bin/env python3
"""Exercise the solver's own materialized precision trees in isolated build directories."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tool" / "precision"))
sys.dont_write_bytecode = True
from materialize_sources import materialize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-root", required=True, type=Path)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    output = args.build_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TMPDIR": str(output), "TEMP": str(output), "TMP": str(output)}
    for bits in (32, 64):
        source = materialize(ROOT, bits, output)
        for name in ("Contracts", "WallContracts", "WallSpecies", "SpeciesInput"):
            host = output / f"{name.lower()}-{bits}"
            subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-O2",
                            "-I", source / "common", ROOT / "tool/operators" / (name + ".cpp"), "-o", host],
                           env=env, check=True)
            subprocess.run([host], env=env, check=True)
        if args.cuda:
            tests = ("DeviceContracts", "MaximumReduction", "DefectGraph", "WedgeFlight", "SpeciesTransport", "ReactingSpecies")
            paths = [ROOT/"tool/operators"/(name+".cu") for name in tests]
            for name in ("material_response_test", "gas_shear_test"):
                paths.append(ROOT/"tool/CHMT"/(name+".cu"))
            for path in paths:
                device = output / f"{path.stem.lower()}-{bits}"
                material = (["-DUGKWP_GAS_SPECIES=3", "-I", source/"applications/CHMT", "-I", source]
                            if path.parent.name == "CHMT" else [])
                subprocess.run([os.environ.get("NVCC", "nvcc"), "-std=c++17", "-O2",
                                "--expt-relaxed-constexpr", "--fmad=false", "-arch=native",
                                *material, "-I", source / "common", path, "-o", device],
                               env=env, check=True)
                subprocess.run([device], env=env, check=True)


if __name__ == "__main__":
    main()
