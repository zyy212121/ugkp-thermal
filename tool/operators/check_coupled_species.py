#!/usr/bin/env python3
"""Audit accepted CHT fields or CHMT CSV snapshots, including restart outputs."""
import argparse
import csv
import json
from pathlib import Path
import re
import struct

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


def radiation(path, cells, audit):
    """Read the actual angular checkpoint. A Krylov trial is not the accepted intensity."""
    if not path.exists():
        return
    with path.open("rb") as handle:
        magic, version, width, saved, directions, _, ready = struct.unpack("<7Q", handle.read(56))
        require(magic == 0x55474B50444F4D31 and version in (2, 3) and width in (4, 8),
                f"invalid radiation metadata in {path}")
        require(cells == saved and directions and ready in (0, 1), f"bad angular layout in {path}")
        count = cells*directions*ready
        require(path.stat().st_size == 56 + width*count*(version-1), f"bad intensity size in {path}")
        audit["directions"] = directions
        if not ready:
            return
        intensity = np.fromfile(handle, dtype="<f"+str(width), count=count).astype(np.float64)
        if version == 3:
            intensity += np.fromfile(handle, dtype="<f"+str(width), count=count)
        require(np.isfinite(intensity).all() and intensity.min() >= 0, f"bad accepted intensity in {path}")
        audit["intensity"] = [float(intensity.min()), float(intensity.max())]


def reports(path, audit):
    # Check every reported window, including the steps preceding the last write.
    worst = {}
    n_dom = n_window = 0
    sites = set()

    def bound(name, value):
        require(0 <= value <= 1, f"{name} residual ratio {value} in {path}")
        worst[name] = max(value, worst.get(name, 0.))

    with path.open(errors="replace") as stream:
        for line in stream:
            if "site=" in line:
                sites.update(int(s) for s in re.findall(r"\bsite=(\d+)", line))
            if "DOM_REPORT " in line:
                n_dom += 1
                fields = dict(re.findall(r"(\w+)=([-+.eE\d]+)", line.replace("\\", "").replace('"', "")))
                require(fields["sourceConverged"] == "1" and fields["lastLinearConverged"] == "1",
                        f"unconverged angular solve in {path}")
                for key in ("source", "material", "transport"):
                    residual, target = float(fields[key+"Residual"]), float(fields[key+"Target"])
                    require(np.isfinite(target) and target >= 0, f"invalid {key} target")
                    bound(key, 0. if residual == target == 0 else residual/target)
            elif "CHMT_IMPLICIT_WINDOW " in line:
                n_window += 1
                fields = dict(re.findall(r"(\w+)=([-+.eE\d]+)", line))
                require(fields["converged"] == "1", f"unconverged material window in {path}")
                for key in ("mass", "cellEnergy", "temperature", "energy"):
                    bound(key, float(fields[key+"ResidualRatio"]))
    if path.name == "log.CHMT":
        require(n_window, "no material windows found")
    if "intensity" in audit:
        require(n_dom, "no radiation report found")
    audit.update(angularSolves=n_dom, windows=n_window, worstResidualRatios=worst, sites=sorted(sites))


def exchange_table(path, count):
    with path.open() as stream:
        header = next(csv.reader(stream))
        data = np.loadtxt(stream, delimiter=",", ndmin=2)
    require(len(set(header)) == len(header) and data.shape == (count, len(header))
            and np.isfinite(data).all(), f"bad exchange records in {path}")
    values = dict(zip(header, data.T))
    require(np.all(values["interval_s"] > 0), f"invalid interval in {path}")
    faces = np.column_stack([values["gas_face"], values["face"]])
    require((faces >= 0).all() and np.equal(faces, np.floor(faces)).all()
            and len(np.unique(faces, axis=0)) == count, f"invalid face pairs in {path}")
    order = np.lexsort((faces[:, 1], faces[:, 0]))
    return {k: v[order] for k, v in values.items()}


def check_faces(path, count, expected, audit):
    values = exchange_table(path, count)
    pairs = set(zip(values["gas_face"], values["face"]))
    require(expected is None or pairs == expected, f"inconsistent interface faces in {path}")
    for key, column in values.items():
        if key.endswith("_J"):
            audit[key] = float(column.sum())
    return pairs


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
    radiation(out/"domWarmStart.bin", cells, audit)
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


def chmt_snapshot(root):
    base = root/"finished" if (root/"finished").is_dir() else root
    accepted = max(base.glob("accepted-*.csv"), key=lambda p: int(p.stem.split("-")[-1]))
    suffix = accepted.name[len("accepted"):]
    with accepted.open() as stream:
        record = next(csv.DictReader(stream))
    return base, suffix, record


def check_chmt(root, eps):
    base, suffix, record = chmt_snapshot(root)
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
    radiation(base/("checkpoint"+Path(suffix).stem)/"domWarmStart.bin",
              len(gas["mass"]), audit)
    pairs = None
    for prefix in ("wall-heat", "wall-radiation"):
        path = base/(prefix+suffix)
        if path.exists() and int(record["interface_faces"]):
            pairs = check_faces(path, int(record["interface_faces"]), pairs, audit)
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


def differences(before, after, ids=None):
    change = np.abs(after-before)
    norm = float(np.abs(before).sum())
    index = int(change.argmax()) if change.size else None
    maximum = float(change[index]) if change.size else 0.
    relative = float(change.sum()/norm) if norm else (0. if not maximum else None)
    where = index if ids is None or index is None else int(ids[index])
    return dict(maxAbs=maximum, maxAbsIndex=where if maximum else None, relativeL1=relative,
                referenceMax=float(np.abs(before).max()) if change.size else 0.)


def particle_table(path):
    def exact_id(token):
        value = int(token)
        require(0 <= value < 2**64, f"bad particle id in {path}")
        return value

    with path.open() as stream:
        names = next(csv.reader([stream.readline()]))
        require(names[:5] == ["id", "status", "state", "cell", "face"]
                and len(names) == len(set(names)) and "mass" in names, f"bad particle header in {path}")
        dtype = np.dtype([(key, "u8" if key == "id" else "i8" if i < 5 else "f8")
                          for i, key in enumerate(names)])
        start = stream.tell()
        if not stream.read(1):
            return np.empty(0, dtype=dtype)
        stream.seek(start)
        data = np.loadtxt(stream, delimiter=",", dtype=dtype, converters={0: exact_id}, ndmin=1)
    data.sort(order="id")
    ids = data["id"]
    require(np.all(ids[1:] != ids[:-1]), f"duplicate particle id in {path}")
    for key in names[5:]:
        require(np.isfinite(data[key]).all(), f"nonfinite particle {key} in {path}")
    return data


def compare_particles(old, new, audit):
    if not old.exists() and not new.exists():
        return
    require(old.exists() and new.exists(), "unpaired particle output")
    first, second = particle_table(old), particle_table(new)
    require(first.dtype == second.dtype, "particle columns differ")
    for key in first.dtype.names[:5]:
        require(np.array_equal(first[key], second[key]), f"particle {key} differs")
    audit.update(matchedParticles=len(first),
                 particleChanges={key: differences(first[key], second[key], first["id"])
                                  for key in first.dtype.names[5:]})


def compare_chmt(reference, trial, eps, audit):
    """A different coupling interval changes the physical problem even at the same end time."""
    other = check_chmt(reference, eps)
    a, left, meta = chmt_snapshot(reference)
    b, right, current = chmt_snapshot(trial)
    require(other["species"] == audit["species"], "gas species order differs")
    for name in ("accepted_steps", "gas_cells", "material_cells", "interface_faces", "gas_mode", "thermo_hash"):
        require(meta[name] == current[name], f"snapshot {name} differs")
    require(float(meta["time"]) == float(current["time"]), "accepted times differ")
    count = int(meta["interface_faces"])
    changes = {}
    for group in ("gas", "material", "mechanics", "wall-heat", "wall-radiation"):
        old, new = a/(group+left), b/(group+right)
        if not old.exists() and not new.exists():
            continue
        require(old.exists() and new.exists(), f"unpaired {group} output")
        if group.startswith("wall-"):
            if not count:
                continue
            first, second = exchange_table(old, count), exchange_table(new, count)
        else:
            first, second = table(old), table(new)
        require(list(first) == list(second), f"{group} field order differs")
        for key, before in first.items():
            after = second[key]
            require(before.shape == after.shape, f"{group}/{key} size differs")
            label = group+"/"+key
            if key in ("cell", "gas_face", "face", "time", "radiation_time", "interval_s"):
                require(np.array_equal(before, after), f"{label} differs")
                continue
            changes[label] = differences(before, after, first.get("gas_face"))
    compare_particles(a/("particles"+left), b/("particles"+right), audit)
    audit.update(reference=str(reference), fieldChanges=changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="+")
    parser.add_argument("--bits", type=int, choices=[32, 64], required=True)
    parser.add_argument("--region", default="fluid")
    parser.add_argument("--species", type=int)
    parser.add_argument("--restart-reference", type=Path, metavar="CHMT_OUTPUT",
                        help="compare accepted fields, particle IDs and matched exchange intervals to a continuous CHMT run")
    parser.add_argument("--reports", action="store_true",
                        help="check solver convergence in log.CHT or log.CHMT beside the case")
    args = parser.parse_args()
    epsilon = np.finfo(np.float32 if args.bits == 32 else np.float64).eps
    for case in args.root:
        if (case/"finished").exists() or next(case.glob("accepted-*.csv"), None):
            result = check_chmt(case, epsilon)
        else:
            result = check_cht(case, args.region, epsilon)
        if args.restart_reference:
            require("materialCells" in result, "restart reference needs CHMT output")
            compare_chmt(args.restart_reference, case, epsilon, result)
        if args.reports:
            log = "log.CHMT" if "materialCells" in result else "log.CHT"
            source = case.parent if case.name == "finished" and not (case/log).is_file() else case
            reports(source/log, result)
        if args.species:
            require(len(result["species"]) == args.species, f"unexpected species count in {case}")
        print(json.dumps(dict(case=str(case), bits=args.bits, **result), allow_nan=False))
