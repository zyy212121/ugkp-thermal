#!/usr/bin/env python3
"""Exercise cold inventories and time-prescribed composition through a real solver."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

sys.dont_write_bytecode = True
from check_species_case import field, audit
from species_case import create_fixed_window


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("n", type=int)
    parser.add_argument("--bits", required=True, type=int, choices=(32, 64))
    parser.add_argument("--steady", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    binary = args.binary.resolve(strict=True)
    n = args.n
    if n < 2:
        parser.error("the inlet swap requires two or more species")
    root.mkdir(exist_ok=False, parents=True)
    shape = (48, 4, 2)
    cells = int(np.prod(shape))
    fractions = [f"Y_g{k}" for k in range(n)]
    densities = ["rho"+f for f in fractions]
    inspected = fractions + densities + ["U", "rho", "rhoE", "p", "T"]
    end = np.zeros(n)
    end[-1] = 1
    if n > 2:
        end[1], end[-1] = .25, .75

    def run(name, *, closed=False, residual=None, table=False, invalid=False):
        path = root/name
        create_fixed_window(path, n, bits=args.bits, shape=shape, steady=args.steady,
               speed=0. if closed else 50., variant="uniform" if closed else "inlet")
        for i, variable in enumerate(fractions):
            initial = (.75*(i == 0)+.25*(i == n-1)) if closed else int(i == 0)
            source = path/"0"/variable
            data = re.sub(r"internalField[^;]*;", f"internalField uniform {initial};", source.read_text())
            if table and (initial or end[i]):
                v = end[i]*.5 if invalid and i == n-1 else end[i]
                values = f"((0 {initial}) (5e-7 {initial}) (1.5e-6 {v}) (5e-6 {v}))"
                data = re.sub(r"in \{[^}]*\}", "in { type uniformFixedValue; uniformValue table "
                              +values+f"; value uniform {initial}; }}", data)
            source.write_text(data)
            if residual is not None:
                stale = residual*(.25*(i == 0)+.75*(i == n-1))
                record = data.replace("object "+variable+";", "object "+densities[i]+";")
                record = re.sub(r"dimensions \[[^]]+\]", "dimensions [1 -3 0 0 0 0 0]", record)
                record = re.sub(r"internalField[^;]*;", f"internalField uniform {stale:.17g};", record)
                (path/"0"/densities[i]).write_text(record)
        env = dict(os.environ, TMPDIR=str(path), TMP=str(path), TEMP=str(path), UGKP_DIAGNOSTIC_WARNINGS="1")
        log = path/("log."+binary.name)
        with log.open("w") as output:
            rc = subprocess.run([str(binary)], cwd=path, env=env, stdout=output, stderr=subprocess.STDOUT).returncode
        if invalid:
            if rc == 0 or "site=2677" not in log.read_text():
                raise ValueError(f"non-unit prescribed mass fractions were not diagnosed in {log}")
            return None
        if rc:
            raise RuntimeError(f"solver exit {rc}, see {log}")
        record = audit(path)
        if record["failed"]:
            raise ValueError(record)
        print(json.dumps(record, allow_nan=False))
        return {k: field(path/record["time"]/k, cells) for k in inspected}

    clean = run("cold", closed=True)
    stale = run("residual", closed=True, residual=float(clean["rho"][0]))
    if not all(np.array_equal(clean[k], stale[k]) for k in inspected):
        raise ValueError("partial inventories overrode primitive cold start")
    fixed = run("fixed")
    timed = run("timed", table=True)
    if args.steady:
        if not all(np.array_equal(fixed[k], timed[k]) for k in inspected):
            raise ValueError("steady boundary advanced in pseudo-time")
        return
    delta = np.stack([timed[k]-fixed[k] for k in densities])
    layers = delta.reshape(n, -1, shape[0]).mean(axis=1)[:, :2]
    inventory = delta.sum(axis=1)*(.048*.004*.002/cells)
    for data in (layers[:, 0], layers[:, 1], inventory):
        if not (data[0] < 0 and np.all(data[end > 0] > 0)):
            raise ValueError(f"missing scheduled inlet transport {data}")
    print(json.dumps(dict(layerDelta=layers.tolist(), inventoryDeltaKg=inventory.tolist()), allow_nan=False))
    run("invalid", table=True, invalid=True)


if __name__ == "__main__":
    main()
