#!/usr/bin/env python3
"""Audit accepted CHT fields or CHMT CSV snapshots, including restart outputs."""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np

from check_species_case import field


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_mass(total, partial, names, eps):
    require(len(names) and len(set(names)) == len(names), "missing or duplicate species")
    require(np.all(np.isfinite(total) & (total > 0)), "invalid total mass")
    require(np.all(np.isfinite(partial) & (partial >= 0)), "invalid species mass")
    error = float(np.max(np.abs(np.sum(partial, axis=0)/total-1)))
    require(error <= 16*eps*len(names), f"species mass closure {error}")
    return dict(cells=len(total), species=names, minPartial=float(partial.min()), relativeMassClosure=error)


def count_cells(path):
    for name in ("rho", "T", "p", "U"):
        if not (path/name).exists():
            continue
        with (path/name).open("rb") as stream:
            m = re.search(rb"internalField\s+nonuniform\s+List<\w+>\s+(\d+)", stream.read(8192))
        if m:
            return int(m[1])
    raise ValueError(f"cannot infer cell count in {path}")


def check_cht(root, region, eps):
    out = max((p for p in root.iterdir() if p.is_dir() and re.fullmatch(r"[0-9e+.\-]+", p.name)),
              key=lambda p: float(p.name))
    require(float(out.name) > 0, "no CHT output")
    gas = out/region
    cells = count_cells(gas)
    names = sorted(p.name[2:] for p in gas.glob("Y_*"))
    require(names and names == sorted(p.name[5:] for p in gas.glob("rhoY_*")), "unpaired fields")
    rho = field(gas/"rho", cells)
    y = np.array([field(gas/("Y_"+s), cells) for s in names])
    partial = np.array([field(gas/("rhoY_"+s), cells) for s in names])
    audit = check_mass(rho, partial, names, eps)
    require(np.all(np.isfinite(y) & (y >= 0) & (y <= 1+4*eps)), "invalid Y")
    error = float(np.max(np.abs(y.sum(axis=0)-1)))
    mismatch = float(np.max(np.abs(partial/rho-y)))
    require(error <= 16*eps*len(names) and mismatch <= 4*eps, f"fraction closure {error}, mismatch {mismatch}")
    audit.update(time=float(out.name), sumY=error, fractionMismatch=mismatch, minY=float(y.min()))
    for name in ("T", "p"):
        values = field(gas/name, cells)
        require(np.all(np.isfinite(values) & (values > 0)), f"invalid gas {name}")
        audit[name] = [float(values.min()), float(values.max())]
    for solid in sorted(p.parent for p in out.glob("*/T") if p.parent != gas):
        values = field(solid/"T", count_cells(solid))
        require(np.all(np.isfinite(values) & (values > 0)), "invalid solid temperature")
        audit[solid.name+"T"] = [float(values.min()), float(values.max())]
    return audit


def table(path):
    with path.open() as stream:
        columns = next(csv.reader(stream))
        values = np.loadtxt(stream, delimiter=",", ndmin=2)
    require(len(columns) == len(set(columns)) == values.shape[1], f"bad columns {path}")
    require(values.size and np.isfinite(values).all(), f"nonfinite data in {path}")
    data = dict(zip(columns, values.T))
    require(np.array_equal(data["cell"], np.arange(len(values))), f"bad cell order in {path}")
    return data


def check_chmt(root, eps):
    base = root/"finished" if (root/"finished").is_dir() else root
    accepted = max(base.glob("accepted-*.csv"), key=lambda p: int(p.stem.split("-")[-1]))
    suffix = accepted.name[len("accepted"):]
    with accepted.open() as stream:
        record = next(csv.DictReader(stream))
    gas = table(base/("gas"+suffix))
    mat = table(base/("material"+suffix))
    names = [s[5:] for s in gas if s.startswith("mass_")]
    require(len(names) > 0, "missing gas composition")
    audit = check_mass(gas["mass"], np.array([gas["mass_"+s] for s in names]), names, eps)
    require(len(gas["volume"]) == int(record["gas_cells"]) and
            len(mat["volume"]) == int(record["material_cells"]), "cell count mismatch")
    for part in (gas, mat):
        for name in ("volume", "temperature"):
            require(np.all(part[name] > 0), f"bad {name}")
    require(np.all(gas["pressure"] > 0), "invalid gas pressure")
    require(np.all((mat["porosity"] >= 0) & (mat["porosity"] <= 1)), "bad porosity")
    for name, data in mat.items():
        if name.startswith("mass_") or name in ("permeability", "conductivity", "pore_pressure"):
            require(np.all(data >= 0), f"negative {name}")
    mechanics = base/("mechanics"+suffix)
    if mechanics.exists():
        stress = table(mechanics)["vonMises"]
        require(len(stress) == len(mat["volume"]) and np.all(stress >= 0), "invalid stress")
        audit["maxVonMises"] = float(stress.max())
    audit.update(time=float(record["time"]), steps=int(record["accepted_steps"]),
                 gasMass={s: float(gas["mass_"+s].sum()) for s in names},
                 materialCells=len(mat["volume"]), gasMode=int(record["gas_mode"]))
    for name, data in (("T", gas["temperature"]), ("p", gas["pressure"]),
                       ("solidT", mat["temperature"]), ("porosity", mat["porosity"]),
                       ("conversion", mat.get("conversion")), ("porePressure", mat.get("pore_pressure"))):
        if data is not None:
            audit[name] = [float(data.min()), float(data.max())]
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="+")
    parser.add_argument("--bits", type=int, choices=[32, 64], required=True)
    parser.add_argument("--region", default="fluid")
    parser.add_argument("--species", type=int)
    args = parser.parse_args()
    epsilon = np.finfo(np.float32 if args.bits == 32 else np.float64).eps
    for case in args.root:
        if (case/"finished").exists() or next(case.glob("accepted-*.csv"), None):
            result = check_chmt(case, epsilon)
        else:
            result = check_cht(case, args.region, epsilon)
        if args.species:
            require(len(result["species"]) == args.species, f"unexpected species count in {case}")
        print(json.dumps(dict(case=str(case), bits=args.bits, **result), allow_nan=False))
