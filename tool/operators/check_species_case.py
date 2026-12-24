#!/usr/bin/env python3
"""Audit species_case.py output against the initial gas and an independent caloric model."""
from pathlib import Path
import argparse
import json
import re
import numpy as np


def field(path, cells):
    raw = path.read_bytes()
    uniform = re.search(rb"internalField\s+uniform\s+([^;]+);", raw)
    width = 3 if b"volVectorField" in raw[:700] else 1
    if uniform:
        v = np.fromstring(uniform[1].replace(b"(", b" ").replace(b")", b" ").decode(), sep=" ")
        return np.tile(v.reshape(width, 1), (1, cells)).squeeze(axis=0) if width == 1 else np.tile(v[:, None], (1, cells))
    m = re.search(rb"internalField\s+nonuniform\s+List<\w+>\s+(\d+)\s*\(", raw)
    if not m or int(m[1]) != cells:
        raise ValueError(f"wrong field length in {path}")
    if b"binary;" in raw[:720]:
        dtype = "<f4" if b"scalar=32" in raw[:800] else "<f8"
        v = np.frombuffer(raw, dtype=dtype, count=cells*width, offset=m.end()).astype(float)
    else:
        text = raw[m.end():raw.index(b";", m.end())].replace(b"(", b" ").replace(b")", b" ")
        v = np.fromstring(text.decode(), sep=" ")
    return v.reshape(cells, width).T if width > 1 else v.reshape(cells)


def audit(root, *, parcels=None):
    mesh = (root/"system/blockMeshDict").read_text()
    cells = int(np.prod([int(x) for x in re.search(r"hex\s*\([^)]*\)\s*\(([^)]+)", mesh)[1].split()]))
    output = max((p for p in root.iterdir() if p.is_dir() and re.fullmatch(r"[0-9e+.\-]+", p.name)), key=lambda p: float(p.name))
    control = (root/"system/controlDict").read_text()
    if not float(output.name) > 0:
        raise RuntimeError(f"no output in {root}")
    steady = "gasUGKPSteady" in control
    closed = not steady and "type cyclic" in mesh
    bits = int(re.search(r"\bprecision\s+(\d+)", (root/"constant/scheme").read_text())[1])
    n = len(list((root/"0").glob("Y_g*")))
    eps = np.finfo(np.float32 if bits == 32 else np.float64).eps
    names = ["g"+str(i) for i in range(n)]
    index = np.arange(n, dtype=float)[:, None]
    reacting = "mixtureChemistry" in (root/"constant/gasModelProperties").read_text()
    gas_constant = 8.31446261815324/(0.028+(0. if reacting else 0.002)*index)
    def mixture(path, group):
        return np.stack([field(path/(group+name), cells) for name in names])
    y0, y, spec = mixture(root/"0", "Y_"), mixture(output, "Y_"), mixture(output, "rhoY_")
    rho, t, p, energy, u = (field(output/name, cells) for name in ("rho", "T", "p", "rhoE", "U"))
    t0, p0, u0 = (field(root/"0"/name, cells) for name in ("T", "p", "U"))
    rho0 = p0/(np.sum(y0*gas_constant, axis=0)*t0)
    def rho_e(m, v, temp):
        h = 20000*index+temp*(1100+80*index+0.005*index*temp)
        return (m*(h-gas_constant*temp+0.5*np.sum(v*v, axis=0))).sum(axis=0)
    expected = rho_e(spec, u, t)
    initial = y0*rho0
    energy0 = rho_e(initial, u0, t0)
    budget = initial.sum(axis=1)
    if not all(np.isfinite(a).all() for a in (y0, y, spec, rho, t, p, u, energy)) or min(t.min(), rho.min(), p.min()) <= 0:
        raise ValueError("non-finite state or non-positive thermodynamics")
    result = dict(case=root.name, species=n, bits=bits, cells=cells, time=output.name, steady=steady,
                  closed=closed, yMin=y.min(), yMax=y.max(), rhoYMin=spec.min(), sumY=np.abs(y.sum(axis=0)-1).max(),
                  sumRhoY=np.abs(spec.sum(axis=0)/rho-1).max(), consistency=np.abs(spec/rho-y).max(),
                  idealGas=np.abs((spec*gas_constant).sum(axis=0)*t/p-1).max(),
                  energy=np.abs(expected/energy-1).max(), yChange=np.abs(y-y0).max())
    if closed:
        end_mass = spec.sum(axis=1)
        if reacting:
            # g0 -> g1, k=1000/s. The sum of the reacting pair and every
            # passive inventory are invariants. Check the solution as well.
            rate = 1000.
            duration = float(output.name)
            dt = float(re.search(r"\bdeltaT\s+([^;]+)", control)[1])
            result["rateError"] = abs(end_mass[0]/budget[0]-np.exp(-rate*duration))
            budget = np.r_[budget[:2].sum(), budget[2:]]
            end_mass = np.r_[end_mass[:2].sum(), end_mass[2:]]
        result["speciesDrift"] = np.divide(end_mass-budget, budget,
                                           out=np.zeros_like(budget), where=budget!=0).tolist()
        if np.any(budget==0):
            result["initiallyAbsentMass"] = float(np.abs(end_mass[budget==0]).sum())
        result["massDrift"] = rho.sum()/rho0.sum()-1
        if "type wall" not in mesh:
            result["energyDrift"] = energy.sum()/energy0.sum()-1
    limits = {"sumY": 16*n*eps, "sumRhoY": 16*n*eps, "consistency": 4*eps,
              "idealGas": 128*n*eps, "energy": 256*n*eps,
              "speciesDrift": 128*n*eps, "massDrift": 128*n*eps, "energyDrift": 128*n*eps}
    if "initiallyAbsentMass" in result:
        limits["initiallyAbsentMass"] = 0.
    if "rateError" in result:
        # Cover second-order splitting/integration and one storage round per stage.
        limits["rateError"] = (rate*duration)*(rate*dt)**2 + 8*(1+duration/dt)*eps
    result["failed"] = [k for k, tol in limits.items() if k in result and not np.all(np.abs(result[k]) <= tol)]
    if result["yMin"] < 0 or result["rhoYMin"] < 0 or result["yMax"] > 1+4*eps:
        result["failed"].append("positivity")
    if parcels is None:
        parcels = not steady and not closed and bool(re.search(
            r"\bparticleTemperatureTransport\s+true\s*;", (root/"constant/particleProperties").read_text()))
    if parcels:
        with (output/"gpuResidentStrictParticles.dat").open("rb") as f:
            result["parcels"] = int(f.readline().split()[1])
        void = field(output/"epsilonS", cells)
        tp = field(output/"Tp", cells)
        active = void > 0
        if (not result["parcels"] or not active.any() or not np.isfinite(void).all()
                or void.min() < 0 or void.max() >= 1 or not np.isfinite(tp[active]).all()
                or not (tp[active] < 900).any() or not (tp[active] > 600).any()):
            result["failed"].append("missing parcel heat exchange")
        if reacting and not (y[0].mean() < y0[0].mean() and y[1].mean() > y0[1].mean()):
            result["failed"].append("missing coupled chemistry")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, nargs="+")
    failed = 0
    for case in parser.parse_args().cases:
        record = audit(case)
        print(json.dumps(record, allow_nan=False))
        failed += bool(record["failed"])
    raise SystemExit(int(failed > 0))
