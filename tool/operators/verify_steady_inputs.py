#!/usr/bin/env python3
"""Run gasUGKPSteady on absent, dormant and nonzero particle inputs."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
from species_case import create_fixed_window, foam


def field(directory, name="epsilonS", initial="0", inlet="fixedValue; value uniform 0",
          outlet="zeroGradient"):
    vector = name in ("rhoUs", "Us")
    foam(directory/"0", name, f"""
dimensions [0 0 0 0 0 0 0];
internalField uniform {initial};
boundaryField
{{
    in {{ type {inlet}; }}
    out {{ type {outlet}; }}
    lower {{ type symmetryPlane; }}
    upper {{ type symmetryPlane; }}
    front {{ type symmetryPlane; }}
    back {{ type symmetryPlane; }}
}}""", "volVectorField" if vector else "volScalarField")


def probes(root, binary, n, bits):
    template = root/"template"
    shape = (48, 4, 2)
    cells = math.prod(shape)
    create_fixed_window(template, n, bits=bits, steady=True, shape=shape, variant="inlet")
    patches = {
        "interior": dict(initial="1e-24"),
        "inflow": dict(inlet="fixedValue; value uniform 1e-18"),
        "future": dict(inlet="uniformFixedValue; uniformValue table ((0 0) (1 0.01)); value uniform 0"),
        "backflow": dict(outlet="inletOutlet; inletValue uniform 0.1; value uniform 0"),
        "vector": dict(name="rhoUs", initial="(0 0 1e-16)", inlet="zeroGradient"),
        **{name: dict(name=name, initial="1e-16") for name in ("rhoDs", "rhoEs", "rhoHp")},
    }
    mirrors = {
        "parcels": ("Particles", f"FP{bits} 1 8192\n"),
        "invalid": ("Particles", "unreadable\n"),
        "residual": ("SourceResidual", "1\n0 1e-24\n"),
        "aperture": ("EpsGPrev", f"{cells}\n.9\n" + "1\n"*(cells-1)),
    }
    for tag in (*patches, *mirrors, "absent", "dormant"):
        case = root/tag
        shutil.copytree(template, case)
        reject = tag in patches or tag in mirrors
        if tag in patches:
            field(case, **patches[tag])
        elif tag in mirrors:
            suffix, data = mirrors[tag]
            (case/"0"/f"gpuResidentStrict{suffix}.dat").write_text(data)
        elif tag == "dormant":
            field(case)
            # A size, temperature, velocity or legacy switch is not an inventory.
            field(case, "rhoUs", "(0 0 0)", "zeroGradient")
            field(case, "Tp", "500", "fixedValue; value uniform 500")
            field(case, "Us", "(10 0 0)", "fixedValue; value uniform (10 0 0)")
            foam(case/"constant", "particleProperties",
                 "rhoS 1000;\ndS 1e-5;\nparcelMass 1e-9;\ninjectionParcelMass 2e-9;")
            with (case/"constant/schedulingProperties").open("a") as out:
                out.write("gpuResidentPureGasOnly false;\n")
            (case/"0/gpuResidentStrictParticles.dat").write_text(f"FP{bits} 0 8192\n")
            (case/"0/gpuResidentStrictSourceResidual.dat").write_text("1\n0 0\n")
        env = dict(os.environ, TMPDIR=str(case), TMP=str(case), TEMP=str(case))
        log = case/"log.steady"
        with log.open("w") as output:
            status = subprocess.run([binary], cwd=case, env=env, stdout=output,
                                    stderr=subprocess.STDOUT).returncode
        text = log.read_text(errors="replace")
        if reject:
            ok = status != 0 and "gasUGKPSteady is gas-only" in text and "Use gasUGKP" in text
        else:
            ok = (status == 0 and re.search(r"UGKP_REPRO step=40\b", text) is not None
                  and not any(case.glob("40/gpuResidentStrict*Particles*")))
        yield dict(case=tag, expectedRejection=reject, status=status, passed=ok)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("binary", type=Path)
    p.add_argument("n", type=int)
    p.add_argument("--bits", type=int, required=True, choices=(32, 64))
    args = p.parse_args()
    root = args.root.resolve()
    root.mkdir(exist_ok=False, parents=True)
    with (root/"checks.jsonl").open("w") as log:
        for record in probes(root, args.binary.resolve(strict=True), args.n, args.bits):
            print(json.dumps(record), file=log, flush=True)
            if not record["passed"]:
                raise RuntimeError(f"unexpected steady result in {root / record['case']}")
    print(root.name, "PASS")


if __name__ == "__main__":
    main()
