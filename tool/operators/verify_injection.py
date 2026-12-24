#!/usr/bin/env python3
"""Check scheduled inlet mass, particle sampling and continuation across scheduling, time steps and continuation."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"restart"))
from gas_particle_restart import collect_restart, read_eddy_history
from species_case import create


FRACTIONS = ((0, 0), (1e-6, .001), (2e-6, .0015), (4e-6, .001))


def replace(path, pattern, value, expected=1):
    data, count = re.subn(pattern, value, path.read_text())
    if count != expected:
        raise ValueError(f"unexpected input template in {path}")
    path.write_text(data)


def prepare(case, n, bits):
    create(case, n, variant="parcels", bits=bits)
    replace(case/"system/controlDict", "writeInterval 40;", "writeInterval 20;")
    particles = case/"constant/particleProperties"
    replace(particles, "1e-11;", "5e-13;", 2)
    with particles.open("a") as out:
        out.write("dMin 4e-6;\ndMax 3.5e-5;\nparticleInjectionVelocity (55 0 0);\n")
    for field, values in (("epsilonS", FRACTIONS),
                          ("theta", ((0, 0), (1e-6, .002), (2e-6, 0), (4e-6, .001)))):
        table = " ".join(f"({t} {x})" for t, x in values)
        replace(case/"0"/field, r"in \{[^}]+\}",
                f"in {{ type uniformFixedValue; uniformValue table ({table}); value uniform 0; }}")


def solve(case, binary, level, bits, steps=40):
    replace(case/"constant/schedulingProperties", "gasCell L2;", f"gasCell {level};")
    env = dict(os.environ, UGKP_PRECISION=str(bits), UGKP_DIAGNOSTIC_WARNINGS="1",
               TMPDIR=str(case), TMP=str(case), TEMP=str(case))
    log = case/"log.gasUGKP"
    with log.open("w") as stream:
        subprocess.run([binary], cwd=case, stdout=stream, stderr=subprocess.STDOUT, env=env, check=True)
    text = log.read_text()
    if f"gasCell={level}" not in text or f"UGKP_REPRO step={steps} " not in text:
        raise ValueError(f"missing schedule or last step in {log}")
    frames = sorted((p for p in case.iterdir() if p.is_dir() and p.name[0].isdigit()),
                    key=lambda p: float(p.name))
    if len(frames) != 3 or not np.allclose([float(i.name) for i in frames], [0, 2e-6, 4e-6],
                                           rtol=1e-12, atol=0):
        raise ValueError(f"unexpected saved times in {case}")
    q = collect_restart(frames[-1]/"gpuResidentStrictParticles.dat")
    ids = q["orig_id"]
    if not ids.size or len(np.unique(ids)) != ids.size:
        raise ValueError(f"non-unique or absent parcel IDs in {case}")
    clocks, serials = read_eddy_history(frames[-1]/"gpuResidentStrictParticles.dat")
    if clocks is not None or serials is None or len(serials) != 16:
        raise ValueError(f"expected per-face serials and no dispersion clocks in {case}")
    ordered = np.sort(ids)
    expected = np.concatenate([np.arange(int(size), dtype=np.uint64) + np.uint64((face << 40) + 2**31)
                               for face, size in enumerate(serials)])
    if not np.array_equal(expected, ordered):
        raise ValueError(f"missing or repeated inlet sequence in {case}")
    residual = np.loadtxt(frames[-1]/"gpuResidentStrictSourceResidual.dat", skiprows=1, ndmin=2)
    if residual.shape != (16, 2) or np.any(residual[:, 1] < 0) or np.any(residual[8:, 1] != 0):
        raise ValueError(f"invalid residuals on the eight inlet and eight outlet faces in {case}")
    dt = 4e-6/steps
    times, eps = zip(*FRACTIONS)
    requested = 1000 * 55 * (.004*.002) * dt * np.interp(np.arange(1, steps+1)*dt, times, eps).sum()
    gap = abs((q["pm"].sum() + residual[:, 1].sum())/requested - 1)
    tol = np.finfo(f"f{bits//8}").eps
    if not gap < 64*tol:
        raise ValueError(f"relative inlet mass error {gap} in {case}")
    diameters = q["pd"]
    if (not np.all((diameters >= 4e-6*(1-tol)) & (diameters <= 3.5e-5*(1+tol)))
            or np.ptp(diameters) < 1e-5 or not q["pTheta"].max() > 0):
        raise ValueError(f"missing or invalid inlet samples in {case}")
    order = np.argsort(ids)
    print(json.dumps(dict(case=case.name, packets=len(ids), relativeMassError=gap,
                          meanDiameter=float(diameters.mean())), allow_nan=False), flush=True)
    return frames[1], {key: q[key][order] for key in ("orig_id", "rng", "pd", "pm")}, residual


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("binary", type=Path)
    p.add_argument("n", type=int)
    p.add_argument("--bits", required=True, choices=(32, 64), type=int)
    args = p.parse_args()
    root, binary = args.root.resolve(), args.binary.resolve(strict=True)
    root.mkdir(parents=True)
    template = root/"input"
    prepare(template, args.n, args.bits)
    for tag in ("L2", "repeat", "L1", "L0", "resume", "newSeed"):
        case = root/tag
        shutil.copytree(template, case)
        if tag == "resume":
            shutil.copytree(middle, case/middle.name)
            replace(case/"system/controlDict", "startTime 0;", f"startTime {middle.name};")
        if tag == "newSeed":
            with (case/"constant/particleProperties").open("a") as out:
                out.write("gpuResidentRandomSeed 17091;\n")
        snapshot, data, residual = solve(case, binary, tag if tag in ("L1", "L0") else "L2", args.bits)
        if tag == "L2":
            middle, reference, budget = snapshot, data, residual
        elif tag == "newSeed":
            if np.array_equal(np.sort(data["pd"]), np.sort(reference["pd"])):
                raise ValueError("diameters independent of requested random seed")
        else:
            for name in data:
                if not np.array_equal(reference[name], data[name]):
                    raise ValueError(f"mismatched {name} for {tag}")
            if not np.array_equal(residual, budget):
                raise ValueError(f"mismatched face residuals for {tag}")

    refined = root/"refined"
    shutil.copytree(template, refined)
    replace(refined/"system/controlDict", r"\bdeltaT\s+[^;]+;", "deltaT 5e-8;")
    replace(refined/"system/controlDict", "writeInterval 20;", "writeInterval 40;")
    _, data, _ = solve(refined, binary, "L2", args.bits, steps=80)
    common, left, right = np.intersect1d(reference["orig_id"], data["orig_id"],
                                         assume_unique=True, return_indices=True)
    if len(common) != min(len(reference["orig_id"]), len(data["orig_id"])):
        raise ValueError("inlet sequences differ before the shorter run's last emitted packet")
    for name in ("pd", "pm"):
        if not np.array_equal(reference[name][left], data[name][right]):
            raise ValueError(f"sampled {name} depends on time-step partition")
    print(json.dumps(dict(matchedAcrossSteps=len(common))), flush=True)

    dense = root/"dense"
    shutil.copytree(template, dense)
    replace(dense/"constant/particleProperties", "5e-13;", "4e-15;", 2)
    replace(dense/"constant/schedulingProperties", "50000;", "650000;")
    _, packets, _ = solve(dense, binary, "L2", args.bits)
    if packets["pm"].size < 450000:
        raise ValueError("dense injection lost particles")


if __name__ == "__main__":
    main()
