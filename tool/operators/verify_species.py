#!/usr/bin/env python3
"""Exercise one installed build in a fresh, user-supplied output directory."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True
from species_case import create_fixed_window
from check_species_case import audit, field

PROFILES = {
    "smooth": {},
    "traceOrder": {"variant": "step", "diffusion": 1000., "wall": "lowRe",
                   "integrator": "SSPRK3", "muscl": True},
    "reactor": {"variant": "reactor"},
    "parcels": {"variant": "parcels"},
    "step": {"variant": "step"},
    "inlet": {"variant": "inlet", "flux": "SLAU2"},
    "high": {"wall": "wallFunction"},
    "low": {"wall": "lowRe"},
    "ode": {"wall": "equilibriumOde"},
    "layer": {"wall": "finiteRate"},
    "constant": {"wall": "constantTransport"},
    "hll": {"flux": "Kurganov"},
    "rusanov": {"flux": "Tadmor"},
    "muscl": {"muscl": True},
    "rk2": {"integrator": "SSPRK2"},
    "rk3": {"integrator": "SSPRK3", "muscl": True},
    "rk3Mass": {"integrator": "SSPRK3", "variant": "step", "wall": "lowRe",
                "steps": 2496, "dt": 1e-8, "shape": (96, 9, 6)},
    "sstRK2": {"integrator": "SSPRK2", "wall": "wallFunction", "adaptive": True},
    "sstRK3": {"integrator": "SSPRK3", "wall": "lowRe", "adaptive": True, "muscl": True,
               "variant": "step", "diffusion": 10000.},
    "diffusion": {"variant": "step", "diffusion": 10000., "speed": 0.},
}


def run(root, binary, n, bits, steady, profile, shape=None, *, order=None):
    directory = root/profile if order is None else root/(profile+"Reordered")
    options = PROFILES[profile].copy()
    if shape is not None:
        options["shape"] = shape
    muscl = options.pop("muscl", False)
    create_fixed_window(directory, n, bits=bits, steady=steady, species_order=order, **options)
    if muscl:
        for file in (directory/"system/fvSchemes", directory/"constant/scheme"):
            text = file.read_text().replace("Gauss upwind", "Gauss MUSCL")
            file.write_text(text.replace("fluxScheme HLLC;", "fluxScheme HLLC;\ngasLimiter barthJespersen;"))
    env = dict(os.environ, TMPDIR=str(directory), TMP=str(directory), TEMP=str(directory),
               UGKP_DIAGNOSTIC_WARNINGS="1")
    log = directory/("log."+binary.name)
    with log.open("w") as output:
        subprocess.run([str(binary)], cwd=directory, env=env, stdout=output,
                       stderr=subprocess.STDOUT, check=True)
    text = log.read_text()
    mode = 2 if profile == "reactor" or (profile == "parcels" and n > 1) else 1
    if f"Ns={n} mode={mode}" not in text:
        raise ValueError("missing mixture execution")
    check = audit(directory, parcels=profile == "parcels")
    if options.get("adaptive"):
        if not math.isclose(float(check["time"]), 4e-6, rel_tol=1e-12):
            raise ValueError("adaptive run stopped before its end time")
    elif not re.search(rf"UGKP_REPRO step={options.get('steps', 40)}\b", text):
        raise ValueError("missing last step")
    check["sites"] = sorted(set(map(int, re.findall(r"\bsite=(\d+)", text))))
    if n > 1 and not check["yChange"] > 0:
        check["failed"].append("stationary species")
    return check


def trace_order(root, binary, n, bits, steady, shape):
    if n < 2 or steady:
        raise ValueError("traceOrder requires a transient mixture")
    indices = list(range(n))
    order = indices[1::2]+indices[::2][::-1]
    first = run(root, binary, n, bits, False, "traceOrder", shape)
    second = run(root, binary, n, bits, False, "traceOrder", shape, order=order)
    if first["cells"] != second["cells"] or first["time"] != second["time"]:
        raise ValueError("unequal endpoints after species permutation")
    delta = {}
    names = [f"{p}_g{i}" for p in ("Y", "rhoY") for i in indices]
    for name in ["rho", "p", "T", "U", "rhoE", *names]:
        a, b = (field(root/row["case"]/row["time"]/name, row["cells"]) for row in (first, second))
        delta[name] = float(abs(a-b).max())
    first["permutation"] = dict(order=order, audit=second, maxAbs=delta)
    first["sites"] = sorted(set(first["sites"]) | set(second["sites"]))
    first["failed"].extend("reordered "+s for s in second["failed"])
    return first


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("n", type=int)
    parser.add_argument("--bits", type=int, required=True, choices=(32, 64))
    parser.add_argument("--steady", action="store_true")
    parser.add_argument("--shape", nargs=3, type=int, metavar=("NX", "NY", "NZ"))
    parser.add_argument("--profiles", nargs="+", choices=tuple(PROFILES))
    args = parser.parse_args()
    if args.shape and min(args.shape) < 1:
        parser.error("all grid dimensions must be positive")
    root = args.root.resolve()
    binary = args.binary.resolve(strict=True)
    root.mkdir(exist_ok=False, parents=True)
    failures = 0
    with (root/"audit.jsonl").open("w") as out:
        for profile in args.profiles or PROFILES:
            if not args.profiles:
                if args.steady and (PROFILES[profile].get("adaptive") or profile in ("reactor", "parcels", "rk3Mass", "traceOrder")):
                    continue
                if args.n < 2 and profile in ("reactor", "traceOrder"):
                    continue
            try:
                if profile == "traceOrder":
                    record = trace_order(root, binary, args.n, args.bits, args.steady, args.shape)
                else:
                    record = run(root, binary, args.n, args.bits, args.steady, profile, args.shape)
            except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
                record = dict(case=profile, failed=[str(error)])
            print(json.dumps(record, allow_nan=False), file=out, flush=True)
            print(root.name, profile, record["failed"] or "PASS", record.get("sites", []), flush=True)
            failures += bool(record["failed"])
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
