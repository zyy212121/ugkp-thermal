import os
import re
import shutil
import struct
import sys

src = os.path.expanduser(sys.argv[1])
dst = os.path.expanduser(sys.argv[2])
frame = os.path.expanduser(sys.argv[3]) if sys.argv[3] != 'none' else None
start = sys.argv[4]
end = sys.argv[5]
write = sys.argv[6]
particles = sys.argv[7] == 'on'
threads_log = sys.argv[8] if len(sys.argv) > 8 else '500'

if os.path.exists(dst):
    shutil.rmtree(dst)
for d in (start, 'constant', 'system'):
    os.makedirs(f'{dst}/{d}')
shutil.copytree(f'{src}/constant/polyMesh', f'{dst}/constant/polyMesh')


def header(cls, obj, loc, fmt='ascii'):
    return (f'FoamFile\n{{\n    format      {fmt};\n    class       {cls};\n'
            f'    location    "{loc}";\n    object      {obj};\n}}\n\n')


def read_internal(path):
    raw = open(path, 'rb').read()
    i = raw.index(b'internalField')
    m = re.compile(rb'internalField\s+nonuniform\s+List<(scalar|vector)>\s*(\d+)\s*\(').match(raw, i)
    if m is None:
        m2 = re.compile(rb'internalField\s+uniform\s+([^;]+);').match(raw, i)
        return ('uniform', m2.group(1).decode())
    kind = m.group(1).decode()
    n = int(m.group(2))
    k = 1 if kind == 'scalar' else 3
    binary = b'format      binary' in raw[:i] or re.search(rb'format\s+binary', raw[:i]) is not None
    body = m.end()
    if binary:
        vals = struct.unpack_from(f'<{n*k}d', raw, body)
    else:
        txt = raw[body:].decode()
        nums = re.findall(r'[-+0-9.eE]+', txt[:txt.index(')\n;') if k == 1 else None])
        vals = [float(v) for v in nums[:n*k]]
    if k == 1:
        return ('scalar', list(vals))
    return ('vector', [tuple(vals[3*j:3*j + 3]) for j in range(n)])


def internal_text(kind, vals):
    if kind == 'uniform':
        return f'uniform {vals}'
    if kind == 'scalar':
        body = '\n'.join(repr(float(v)) for v in vals)
        return f'nonuniform List<scalar>\n{len(vals)}\n(\n{body}\n)'
    body = '\n'.join(f'({v[0]!r} {v[1]!r} {v[2]!r})' for v in vals)
    return f'nonuniform List<vector>\n{len(vals)}\n(\n{body}\n)'


cyc_bc = '    wedgeBack { type wedge; }\n    wedgeFront { type wedge; }\n    defaultFaces { type empty; }\n'


def field(name, cls, dims, uniform, bcs, mapped=True):
    internal = f'uniform {uniform}'
    if frame and mapped and os.path.exists(f'{frame}/{name}'):
        kind, vals = read_internal(f'{frame}/{name}')
        internal = internal_text(kind, vals)
    s = header(cls, name, start) + f'dimensions      {dims};\n\ninternalField   {internal};\n\nboundaryField\n{{\n'
    for p, v in bcs:
        s += f'    {p} {{ {v} }}\n'
    s += cyc_bc + '}\n'
    open(f'{dst}/{start}/{name}', 'w').write(s)


field('U', 'volVectorField', '[0 1 -1 0 0 0 0]', '(0 0 0)',
      [('inlet', 'type zeroGradient;'),
       ('outlet', 'type inletOutlet; inletValue uniform (0 0 0); value uniform (0 0 0);'),
       ('fluid_to_solid', 'type noSlip;')])
field('p', 'volScalarField', '[1 -1 -2 0 0 0 0]', '101325',
      [('inlet', 'type fixedValue; value uniform 4000000;'),
       ('outlet', 'type waveTransmissive; psi thermo:psi; gamma 1.2; fieldInf 101325; '
                  'lInf 0.0693549; value uniform 101325;'),
       ('fluid_to_solid', 'type zeroGradient;')])
field('T', 'volScalarField', '[0 0 0 1 0 0 0]', '300',
      [('inlet', 'type fixedValue; value uniform 3500;'),
       ('outlet', 'type zeroGradient;'),
       ('fluid_to_solid', 'type fixedValue; value uniform 300;')])
field('k', 'volScalarField', '[0 2 -2 0 0 0 0]', '1.52223',
      [('inlet', 'type fixedValue; value uniform 1.52223;'),
       ('outlet', 'type inletOutlet; inletValue uniform 1.52223; value uniform 1.52223;'),
       ('fluid_to_solid', 'type kqRWallFunction; value uniform 1.52223;')])
field('omega', 'volScalarField', '[0 0 -1 0 0 0 0]', '247.536',
      [('inlet', 'type fixedValue; value uniform 247.536;'),
       ('outlet', 'type inletOutlet; inletValue uniform 247.536; value uniform 247.536;'),
       ('fluid_to_solid', 'type omegaWallFunction; beta1 0.075; blended false; value uniform 247.536;')])
field('nut', 'volScalarField', '[0 2 -1 0 0 0 0]', '0',
      [('inlet', 'type calculated; value uniform 0;'),
       ('outlet', 'type calculated; value uniform 0;'),
       ('fluid_to_solid', 'type nutkWallFunction; kappa 0.41; E 9.8; value uniform 0;')])
field('alphac', 'volScalarField', '[0 0 0 0 0 0 0]', '1',
      [('inlet', 'type zeroGradient;'),
       ('outlet', 'type zeroGradient;'),
       ('fluid_to_solid', 'type zeroGradient;')], mapped=False)

if frame:
    for f in ('gpuResidentStrictParticles.dat', 'gpuResidentStrictSourceResidual.dat'):
        if os.path.exists(f'{frame}/{f}'):
            shutil.copy(f'{frame}/{f}', f'{dst}/{start}/{f}')

c = 'constant'
open(f'{dst}/{c}/physicalProperties', 'w').write(header('dictionary', 'physicalProperties', c) + '''thermoType
{
    type            hePsiThermo;
    mixture         pureMixture;
    transport       const;
    thermo          hConst;
    equationOfState perfectGas;
    specie          specie;
    energy          sensibleInternalEnergy;
}

mixture
{
    specie { molWeight 28.970253; }
    thermodynamics { Cp 1722; Hf 0; }
    transport { mu 9.29152148664344e-05; Pr 0.4; }
}
''')
open(f'{dst}/{c}/momentumTransport', 'w').write(header('dictionary', 'momentumTransport', c) + '''simulationType RAS;

RAS
{
    model           kOmegaSST;
    turbulence      on;
    printCoeffs     on;
    kOmegaSSTCoeffs
    {
        alphaK1 0.85; alphaK2 1.0; alphaOmega1 0.5; alphaOmega2 0.856;
        beta1 0.075; beta2 0.0828; betaStar 0.09;
        gamma1 0.5555555555555556; gamma2 0.44;
        a1 0.31; b1 1.0; c1 10.0; F3 false;
    }
}
''')
open(f'{dst}/{c}/demProperties', 'w').write(header('dictionary', 'demProperties', c) + '''rhoS                2800;
parcelMass          1e-10;
restitution         0.9;
neighbourShell      4;
timeScaleConstant   0.15;
dS                  1e-05;
dn                  2;
dMin                1e-06;
dMax                8e-04;
inletSolidFraction  0.001071716527565;
inletPatch          inlet;
seed                12345;

particleWallCoeffs
{
    default         0.5;
    outlet          0;
}
''')
s = 'system'
open(f'{dst}/{s}/controlDict', 'w').write(header('dictionary', 'controlDict', s) + f'''application     ugkpDemFoam;
startFrom       latestTime;
startTime       {start};
stopAt          endTime;
endTime         {end};
deltaT          1e-8;
writeControl    adjustableRunTime;
writeInterval   {write};
purgeWrite      0;
writeFormat     binary;
writePrecision  12;
writeCompression off;
timeFormat      general;
timePrecision   12;
runTimeModifiable false;
''')
open(f'{dst}/{s}/fvSchemes', 'w').write(header('dictionary', 'fvSchemes', s) + '''ddtSchemes { default Euler; }

gradSchemes { default Gauss linear; }

divSchemes
{
    default                         none;
    div(alphaRhoPhi,k)              Gauss upwind;
    div(alphaRhoPhi,omega)          Gauss upwind;
}

laplacianSchemes { default Gauss linear corrected; }

interpolationSchemes { default linear; }

snGradSchemes { default corrected; }

wallDist { method meshWave; }
''')
open(f'{dst}/{s}/fvSolution', 'w').write(header('dictionary', 'fvSolution', s) + f'''solvers
{{
    "(k|omega)"
    {{
        solver          PBiCGStab;
        preconditioner  DILU;
        tolerance       1e-10;
        relTol          0;
    }}
}}

coupling
{{
    solveParticles          {'true' if particles else 'false'};
    thermalizeTheta         true;
    alphacMin               0.37;
    Prt                     0.85;
    rhoMin                  1e-12;
    TMin                    1;
    maxCo                   0.7;
    maxDeltaT               1e-6;
    maximumTimeStepGrowth   1.1;
    courantUpdateInterval   1000;
    logInterval             {threads_log};
    sortInterval            200;
}}
''')
print('case written', dst)
