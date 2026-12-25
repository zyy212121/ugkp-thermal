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


def check_shared(sources):
    """Keep numerical operators in the same source across materialized field precisions."""
    fp32, fp64 = sources
    distinct = {
        Path("applications/CHMT/core/MaterialStateLayout.inc"),
        Path("common/PrecisionBuild.H"),
        Path("common/GpuPrecisionTypes.H"),
        Path("common/ParticleFieldManifest.json"),
        Path("common/gpu/ScaledThermalSum.H"),
    }
    paths = set()
    for tree in (fp32, fp64):
        for component in ("applications", "common", "gpu"):
            if not (tree / component).is_dir():
                raise SystemExit(f"Missing operator directory {tree / component}")
            paths.update(path.relative_to(tree) for path in (tree / component).rglob("*") if path.is_file())
    paths.difference_update(distinct)
    changed = sorted(str(name) for name in paths if not (fp32/name).is_file()
                     or not (fp64/name).is_file() or (fp32/name).read_bytes() != (fp64/name).read_bytes())
    if changed:
        raise SystemExit("Divergent common operators in FP32 and FP64\n" + "\n".join(changed))
    print(f"Verified {len(paths)} shared operator files", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-root", required=True, type=Path)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    output = args.build_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TMPDIR": str(output), "TEMP": str(output), "TMP": str(output)}
    sources = {bits: materialize(ROOT, bits, output) for bits in (32, 64)}
    check_shared(sources.values())
    for bits, source in sources.items():
        subprocess.run([sys.executable, source / "tool/particle_field_contract.py", "--root", source],
                       env=env, check=True)
        for name in ("Contracts", "WallContracts", "WallSpecies", "SpeciesInput"):
            host = output / f"{name.lower()}-{bits}"
            subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-O2",
                            "-I", source / "common", source / "tool/operators" / (name + ".cpp"), "-o", host],
                           env=env, check=True)
            subprocess.run([host], env=env, check=True)
        if args.cuda:
            tests = ("DeviceContracts", "MaximumReduction", "ThermalConvergence", "DefectGraph", "VCycleStorage", "PeriodicFlux", "WedgeFlight", "ParticleProfile", "MovingInjection", "WallDistance", "SpeciesTransport", "ReactingSpecies")
            paths = [source/"tool/operators"/(name+".cu") for name in tests]
            for name in ("material_response_test", "gas_shear_test"):
                paths.append(source/"tool/CHMT"/(name+".cu"))
            paths.append(source/"tool/CHMT/solid_mechanics_test.C")
            for path in paths:
                device = output / f"{path.stem.lower()}-{bits}"
                material = (["-DUGKWP_GAS_SPECIES=3", "-I", source/"applications/CHMT", "-I", source]
                            if path.parent.name == "CHMT" else [])
                inputs = [path]
                if path.name == "solid_mechanics_test.C":
                    mechanics = source/"applications/CHMT/mechanics"
                    inputs = ["-x", "cu", mechanics/"SolidMechanics.cu", mechanics/"SolidMechanics.C", path]
                subprocess.run([os.environ.get("NVCC", "nvcc"), "-std=c++17", "-O2",
                                "--expt-relaxed-constexpr", "--fmad=false", "-arch=native",
                                *material, "-I", source / "common", *inputs, "-o", device],
                               env=env, check=True)
                subprocess.run([device], env=env, check=True)


if __name__ == "__main__":
    main()
