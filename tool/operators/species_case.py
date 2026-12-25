#!/usr/bin/env python3
"""Small SI, equal-volume transport cases for the four supported build sizes and beyond."""
from pathlib import Path
import argparse
import math
import os
import subprocess


def foam(folder, name, body, kind="dictionary"):
    folder.mkdir(exist_ok=True, parents=True)
    (folder/name).write_text(f"FoamFile {{ version 2.0; format ascii; class {kind}; object {name}; }}\n"
                             + body.strip() + "\n")


def create(root, n, *, bits=32, steady=False, shape=(48, 4, 2), variant="smooth",
           wall="slip", flux="HLLC", integrator="Euler", diffusion=1., speed=50., adaptive=False,
           steps=40, dt=1e-7, species_order=None):
    if steps < 1 or not math.isfinite(dt) or dt <= 0:
        raise ValueError("positive count and physical time step required")
    if n < 1 or min(shape) < 1:
        raise ValueError("positive species and cell counts required")
    if steady and adaptive:
        raise ValueError("adaptive physical steps require a transient solver")
    nx, ny, nz = shape
    root.mkdir(exist_ok=False, parents=True)
    fields, constant, system = (root/i for i in ("0", "constant", "system"))
    parcels = variant == "parcels"
    if parcels and steady:
        raise ValueError("particle injection requires a transient solver")
    chemistry = variant == "reactor" or (parcels and n > 1)
    if chemistry and (n < 2 or steady):
        raise ValueError("the split-chemistry time test requires transient gas with at least two species")
    opened = variant == "inlet" or parcels
    solid = wall != "slip"
    turbulent = wall in ("wallFunction", "lowRe", "finiteRate")
    side = "wall" if solid else "symmetryPlane"
    patches = ("type patch;", "type patch;") if opened else (
        "type cyclic; neighbourPatch out;", "type cyclic; neighbourPatch in;")
    foam(system, "blockMeshDict", f"""
convertToMeters 1;
vertices (
    (0 0 0) (0.048 0 0) (0.048 0.004 0) (0 0.004 0)
    (0 0 0.002) (0.048 0 0.002) (0.048 0.004 0.002) (0 0.004 0.002)
);
blocks (hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1));
edges ();
boundary (
    in {{ {patches[0]} faces ((0 4 7 3)); }}
    out {{ {patches[1]} faces ((1 2 6 5)); }}
    lower {{ type {side}; faces ((0 1 5 4)); }}
    upper {{ type {side}; faces ((3 7 6 2)); }}
    back {{ type symmetryPlane; faces ((0 3 2 1)); }}
    front {{ type symmetryPlane; faces ((4 5 6 7)); }}
);
mergePatchPairs ();
""")
    foam(system, "controlDict", f"""
application {"gasUGKPSteady" if steady else "gasUGKP"};
startFrom startTime;
startTime 0;
stopAt endTime;
endTime {steps if steady else format(steps * dt, ".15g")};
deltaT {1 if steady else dt};
writeControl timeStep;
writeInterval {steps};
writeFormat binary;
writePrecision 17;
writeCompression off;
timeFormat general;
timePrecision 17;
logInterval {max(1, steps // 4)};
adjustTimeStep {"yes" if adaptive else "no"};
runTimeModifiable no;
""")
    schemes = f"""
fluxScheme {flux};
ddtSchemes {{ default {integrator}; }}
gradSchemes {{ default Gauss linear; }}
divSchemes {{
    default none;
    div(phi,U) Gauss upwind;
    div(phid,p) Gauss limitedLinear 1;
    div(phi,e) Gauss upwind;
    div(phi,K) Gauss upwind;
    div(phi,(p|rho)) Gauss upwind;
    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;
}}
laplacianSchemes {{ default Gauss linear corrected; }}
interpolationSchemes {{ default linear; }}
snGradSchemes {{ default corrected; }}
wallDist {{ method meshWave; }}
fluxRequired {{ default no; p; }}
"""
    foam(system, "fvSolution", "solvers {}\nUGKP { rhoMin 1e-12; TMin 1; }")
    foam(system, "fvSchemes", schemes)
    foam(constant, "scheme", f"""
precision {bits};
gasNumerics {{ {schemes} }}
gasTimeStep {{ maxCo 0.4; minDeltaT 1e-14; maxDeltaT 1e-6; }}
""")
    foam(constant, "schedulingProperties", """
schemaVersion 2;
workDistribution { gasCell L2; boundaryFace B2; }
""" + ("" if steady else "gpuResidentPureGasOnly false;\ngpuResidentParticleCapacity 50000;\n"
       if parcels else "gpuResidentPureGasOnly true;\n"))
    if not steady:
        foam(constant, "particleProperties", f"""
schemaVersion 1;
rhoS 1000;
dS 1e-5;
parcelMass {"1e-11" if parcels else "1e-9"};
injectionParcelMass {"1e-11" if parcels else "1e-9"};
particleTemperatureTransport {"true" if parcels else "false"};
particleGasHeatTransferModel {"RanzMarshall" if parcels else "none"};
particleWallCoeffs {{ default 1; }}
{"gpuResidentInjectionTp 900;" if parcels else ""}
""")
    foam(constant, "g", "dimensions [0 1 -2 0 0 0 0];\nvalue (0 0 0);", "uniformDimensionedVectorField")
    closure = f"wallTreatment {wall};" if turbulent else ""
    if wall in ("finiteRate", "equilibriumOde", "constantTransport"):
        closure = f"wallTreatment boundaryLayer; boundaryLayer {{ model {wall}; }}"
    turbulence = ("simulationType RAS; RAS { model kOmegaSST; turbulence on; "
                  "turbulentPrandtl 0.85; kOmegaSSTCoeffs { "+closure+" } }"
                  if turbulent else "simulationType laminar; "+closure)
    foam(constant, "fluidProperties", """
schemaVersion 1;
thermoType {
    type hePsiThermo; mixture pureMixture; transport const; thermo hConst;
    equationOfState perfectGas; specie specie; energy sensibleInternalEnergy;
}
mixture {
    specie { molWeight 28; }
    thermodynamics { Cp 1100; Hf 0; }
    transport { mu 2e-5; Pr 0.72; }
}
turbulence { """+turbulence+" }")
    names = ["g"+str(i) for i in range(n)]
    data = []
    for i, name in enumerate(names):
        data.append(f"""{name} {{
    model linearCp; molarMass {0.028 if chemistry else 0.028+0.002*i:.12g}; {"atoms (1);" if chemistry else ""}
    minTemperature 1; maxTemperature 8000;
    coefficients ({1100+80*i} {i*0.01:.10g} {20000*i});
}}""")
    order = list(range(n)) if species_order is None else list(species_order)
    if sorted(order) != list(range(n)):
        raise ValueError("expected a permutation of all species indices")
    d = " ".join(f"{diffusion*(i+1)*2e-5:.12g}" for i in order)
    if chemistry:
        # Deliberately different mechanism and storage order. Equal molecular
        # weights with distinct caloric data conserve mass and change T.
        basis = ["1"] + ["0"]*(n-2) + ["-1"]
        (constant/"kinetics").write_text(f"""
phase gas;
species ({" ".join(names[1:]+names[:1])});
referencePressure 101325;
independentRank 1;
stoichiometricBasis ({" ".join(basis)});
reactions {{ conversion {{
    type elementary; reversible false;
    highRate (1000 0 0); reactants ({n-1} 1); products (0 1);
}} }}
""")
    foam(constant, "gasModelProperties", f"""
gasMode {"mixtureChemistry" if chemistry else "mixtureFrozen"};
{'phase gas; mechanism "kinetics";' if chemistry else ""}
species ({" ".join(names[i] for i in order)});
elements ({"X" if chemistry else ""});
speciesThermo {{
{os.linesep.join(data)}
}}
diffusion {{ model constant; coefficients ({d}); turbulentSchmidt 0.7; }}
""")

    def field(name, dims, value, *, inlet=None, wall_op="zeroGradient;", vector=False):
        if isinstance(value, list):
            text = "\n".join(f"{v:.17g}" for v in value)
            cell = f"nonuniform List<scalar>\n{nx*ny*nz}\n(\n"+(text+"\n")*(ny*nz)+")"
        else:
            cell = "uniform "+str(value)
        left = right = "cyclic;"
        if opened:
            left = "zeroGradient;" if inlet is None else f"fixedValue; value uniform {inlet};"
            right = "fixedValue; value uniform 100000;" if name == "p" else "zeroGradient;"
        sides = wall_op if solid else "symmetryPlane;"
        foam(fields, name, f"""
dimensions [{dims} 0 0 0];
internalField {cell};
boundaryField
{{
    in {{ type {left} }}
    out {{ type {right} }}
    lower {{ type {sides} }}
    upper {{ type {sides} }}
    back {{ type symmetryPlane; }}
    front {{ type symmetryPlane; }}
}}""", "volVectorField" if vector else "volScalarField")

    coords = [(i+0.5)/nx for i in range(nx)]
    field("p", "1 -1 -2 0", 1e5)
    temp = [600+40*math.sin(2*math.pi*x) for x in coords] if variant in ("smooth", "step") else 600
    field("T", "0 0 0 1", temp, inlet=600, wall_op="fixedValue; value uniform 500;")
    vel = f"({speed} 0 0)"
    field("U", "0 1 -1 0", vel, vector=True, inlet=vel, wall_op="noSlip;")
    if turbulent:
        for name, dims, v in (("k", "0 2 -2 0", 2.), ("omega", "0 0 -1 0", 1e4),
                              ("nut", "0 2 -1 0", 2e-4)):
            field(name, dims, v, inlet=v)
    if not steady:
        field("epsilonS", "0 0 0 0", 0, inlet=.001 if parcels else 0)
        field("Us", "0 1 -1 0", "(0 0 0)", vector=True, inlet=vel if parcels else "(0 0 0)")
        field("theta", "0 2 -2 0", 0, inlet=0)
        field("Tp", "0 0 0 1", 300, inlet=900 if parcels else 300)
    for i, name in enumerate(names):
        if variant == "step":
            profile = [float(int(x*n)==i) for x in coords]
        elif variant == "smooth" and n>1:
            profile = [(1+0.96*math.cos(2*math.pi*(x+i/n)))/n for x in coords]
        else:
            profile = [1/n]*nx
        field("Y_"+name, "0 0 0 0", profile, inlet=1/n if parcels else int(i==0))
    env = dict(os.environ, TMPDIR=str(root), TMP=str(root), TEMP=str(root))
    with (root/"log.blockMesh").open("w") as log:
        subprocess.run(["blockMesh"], cwd=root, env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True)


def create_fixed_window(root, n, *, steady=False, steps=40, **options):
    create(root, n, steady=steady, steps=steps, **options)
    if steady:
        with (root/"constant/scheme").open("a") as out:
            out.write(f"\nsteadyGas {{ minimumIterations {steps}; }}\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("n", type=int)
    p.add_argument("--bits", type=int, choices=(32,64), default=32)
    p.add_argument("--steady", action="store_true")
    p.add_argument("--shape", nargs=3, type=int, default=(48,4,2))
    p.add_argument("--variant", choices=("smooth", "step", "inlet", "uniform", "reactor", "parcels"), default="smooth")
    p.add_argument("--wall", choices=("slip", "wallFunction", "lowRe", "equilibriumOde",
                                      "constantTransport", "finiteRate"), default="slip")
    args = p.parse_args()
    create(args.root.resolve(), args.n, bits=args.bits, steady=args.steady, shape=args.shape,
           variant=args.variant, wall=args.wall)
