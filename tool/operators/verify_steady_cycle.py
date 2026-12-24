#!/usr/bin/env python3
"""Test gas-only LTS stopping, frozen boundary time and continuation with the same executable."""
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
from check_species_case import audit, field
from species_case import create


def require(test, message):
    if not test:
        raise ValueError(message)


def solve(case, binary, stop, start=0, converged=False):
    env = dict(os.environ, TMPDIR=str(case), TMP=str(case), TEMP=str(case), UGKP_DIAGNOSTIC_WARNINGS="1")
    logfile = case/"log.gasUGKPSteady"
    with logfile.open("w") as out:
        subprocess.run([binary], cwd=case, env=env, stdout=out, stderr=subprocess.STDOUT, check=True)
    text = logfile.read_text()
    require(f"criteriaReached={int(converged)}" in text, f"stopping criterion in {case}")
    require(f"Steady restart metadata loaded={int(start > 0)}" in text, f"restart flag in {case}")
    iterations = list(map(int, re.findall(r"Steady iteration (\d+) spatial Linf", text)))
    require(iterations == list(range(4, stop-start+1, 4)), f"residual cadence {iterations} in {case}")
    check = audit(case)
    require(not check["failed"] and float(check["time"]) == stop, str(check))
    output = case/str(stop)
    state = dict(line.split() for line in (output/"steadyState.dat").read_text().splitlines())
    require(int(state["iterations"]) == stop and float(state["boundaryTime"]) == 0.00125, str(state))
    require(not list(output.glob("gpuResidentStrict*")) and not (output/"epsilonS").exists(),
            f"unexpected particle outputs in {output}")
    return dict(case=case.name, iterations=iterations, state=state, audit=check)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("n", type=int)
    parser.add_argument("--bits", required=True, type=int, choices=(32, 64))
    args = parser.parse_args()
    root, binary = args.root.resolve(), args.binary.resolve(strict=True)
    root.mkdir(parents=True)
    direct, resumed, uniform = (root/tag for tag in ("direct", "resumed", "uniform"))
    create(uniform, args.n, bits=args.bits, steady=True, variant="uniform", speed=0.)
    settings = "\nsteadyGas { boundaryTime 0.00125; minimumIterations %d; residualInterval 4; }\n"
    with (uniform/"constant/scheme").open("a") as fp:
        fp.write(settings % 9)
    records = [solve(uniform, binary, 12, converged=True)]
    create(direct, args.n, bits=args.bits, steady=True, variant="smooth", wall="lowRe")
    with (direct/"constant/scheme").open("a") as fp:
        fp.write(settings % 41)
    control = direct/"system/controlDict"
    control.write_text(control.read_text().replace("writeInterval 40;", "writeInterval 20;"))
    records.append(solve(direct, binary, 40))
    for part in ("0", "constant", "system", "20"):
        shutil.copytree(direct/part, resumed/part)
    control = resumed/"system/controlDict"
    control.write_text(control.read_text().replace("startTime 0;", "startTime 20;"))
    scheme = resumed/"constant/scheme"
    scheme.write_text(scheme.read_text().replace("boundaryTime 0.00125;", ""))
    records.append(solve(resumed, binary, 40, start=20))
    changes = {}
    cells = records[-1]["audit"]["cells"]
    for source in sorted((direct/"40").iterdir()):
        if not source.is_file() or b"internalField" not in source.read_bytes()[:2048]:
            continue
        a, b = field(source, cells), field(resumed/"40"/source.name, cells)
        require(a.shape == b.shape and np.isfinite(b).all(), source.name)
        delta = np.abs(a-b)
        changes[source.name] = dict(maxAbs=float(delta.max()), count=int(np.count_nonzero(delta)),
                                    relativeL1=float(delta.sum()/max(np.abs(a).sum(), 1.e-30)))
    required = {"rho", "rhoU", "rhoE", "T", "U", "p", "k", "omega", "nut"}
    required.update("rhoY_g"+str(i) for i in range(args.n))
    require(required <= changes.keys(), f"missing fields {required-changes.keys()}")
    result = dict(bits=args.bits, n=args.n, tests=records, changes=changes)
    (root/"continuation.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    largest = max((x["relativeL1"], k) for k, x in changes.items())
    eps = np.finfo(np.float32 if args.bits == 32 else np.float64).eps
    require(largest[0] <= 128*eps, f"direct and resumed fields differ {largest}")
    print(root.name, "PASS", len(changes), largest)


if __name__ == "__main__":
    main()
