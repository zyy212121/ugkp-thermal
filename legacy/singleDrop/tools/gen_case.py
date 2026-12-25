#!/usr/bin/env python3
"""Generate a single-drop CHT case (coldWall1D, gas box + solid block under impactWall).

usage: gen_case.py <template case> <out dir> <json spec>
spec keys: D, V, Tp, Twall, Tgas, rho, theta, solid{rho,Cp,k}, ncell, Lcell, H, nz,
           Hs, nzs, endTime, deltaT, writeInterval
The solid block is big enough that its far boundaries do not matter within the contact time
(checked by the caller: thickness >> sqrt(alpha t_end)).
"""
import json, math, shutil, sys
from pathlib import Path

tpl, out, spec = Path(sys.argv[1]), Path(sys.argv[2]), json.loads(sys.argv[3])
if out.exists():
    raise SystemExit(f"Choose an unused case directory: {out}")
spec.pop("pin", None)
spec.pop("sommerfeld", None)
shutil.copytree(tpl / 'constant', out / 'constant', ignore=shutil.ignore_patterns('polyMesh'))
shutil.copytree(tpl / 'system', out / 'system')
(out / '0').mkdir()

n, L, H, nz = spec['ncell'], spec['Lcell'], spec['H'], spec['nz']
W = n * L
N = n * n * nz
Hs, nzs = spec['Hs'], spec['nzs']
D, V, rho = spec['D'], spec['V'], spec['rho']
hdr = lambda cls, loc, obj: ('FoamFile\n{\n    version 2.0;\n    format ascii;\n    class %s;\n'
                             '    location "%s";\n    object %s;\n}\n\n' % (cls, loc, obj))


def write_restart(path, x, y, z, uz, T, d, m, cell, bits=32):
    """One free-flying parcel in the CHT restart layout (GpuThermalParticleRestartCodec.H, GpuParticleRestartFields.inl).
    bits 32: profile stored as f4 plus pThermalEnthalpyResidual; bits 64: profile f8, no residual."""
    pf = '<f4' if bits == 32 else '<f8'
    import struct
    import numpy as np
    f8 = lambda *v: np.array(v, '<f8').tobytes()
    rec = (f8(x, y, z, 0.0, 0.0, uz, T, 0.0, d, m)
           + np.array([cell, 1], '<i4').tobytes()                  # pCellId, pStatus
           + np.array([123456789, 0], '<u8').tobytes()             # pRng, pOrigId
           + np.array([0], 'u1').tobytes()                         # pStuck
           + np.array([-1], '<i4').tobytes()                       # pStuckFaceId
           + f8(0.0, 0.0, 0.0, 0.0)                                # deposition area, contact duration, max area, peak fraction
           + np.zeros(8, pf).tobytes()                             # pColdNodeSpecificEnthalpy (profile, Disk type)
           + np.zeros(8, '<f8').tobytes()                          # pColdRingSolidMass
           + f8(0.0, 0.0)                                          # pColdFrozenArea, pColdContactAge
           + f8(0.0, 0.0, uz)                                      # puxOld, puyOld, puzOld
           + f8(0.0, 0.0, 0.0)                                     # datum, profile remainder, rebound energy
           + (np.zeros(1, '<f4').tobytes() if bits == 32 else b''))  # pThermalEnthalpyResidual (FP32 only)
    with open(path, 'wb') as fh:
        fh.write(b'FP%d 1 262144 REBOUND\n' % bits + struct.pack('<I', 1) + rec)


def block(z0, z1, nzz, grading, names):
    return hdr('dictionary', 'system', 'blockMeshDict') + f'''convertToMeters 1;

vertices
(
    (0 0 {z0!r}) ({W!r} 0 {z0!r}) ({W!r} {W!r} {z0!r}) (0 {W!r} {z0!r})
    (0 0 {z1!r}) ({W!r} 0 {z1!r}) ({W!r} {W!r} {z1!r}) (0 {W!r} {z1!r})
);

blocks
(
    hex (0 1 2 3 4 5 6 7) ({n} {n} {nzz}) simpleGrading (1 1 {grading})
);

edges ();

boundary
(
    {names[0]} {{ type wall; faces ((0 3 2 1)); }}
    {names[1]} {{ type wall; faces ((4 5 6 7)); }}
    sideWalls {{ type wall; faces ((0 1 5 4) (1 2 6 5) (2 3 7 6) (3 0 4 7)); }}
);

mergePatchPairs ();
'''


(out / 'system/blockMeshDict').write_text(block(0.0, H, nz, 1, ('impactWall', 'top')))
solidSystem = 'graphite' if (tpl / 'system/graphite').is_dir() else 'solid'   # repository template or a generated case
if solidSystem == 'graphite':
    shutil.rmtree(out / 'system/graphite')
    (out / 'system/solid').mkdir()
    for f in ('fvSchemes', 'fvSolution'):
        shutil.copyfile(tpl / 'system/graphite' / f, out / 'system/solid' / f)
(out / 'system/solid/blockMeshDict').write_text(block(-Hs, 0.0, nzs, 0.1, ('back', 'solidInterface')))


def scalar(name, internal, walls, cls='volScalarField'):
    bf = ''.join('    %s\n    {\n        %s\n    }\n' % (p, b) for p, b in walls)
    return hdr(cls, '0', name) + 'dimensions %s;\ninternalField %s;\n\nboundaryField\n{\n%s}\n' % (internal[0], internal[1], bf)


lst = lambda v: 'nonuniform List<scalar>\n%d\n(\n%s)\n' % (N, ''.join('%r\n' % v for _ in range(N)))
lstv = lambda: 'nonuniform List<vector>\n%d\n(\n%s)\n' % (N, '(0 0 0)\n' * N)
zg = 'type zeroGradient;'
P = ('impactWall', 'top', 'sideWalls')
Tg, Tw = spec['Tgas'], spec['Twall']
(out / '0/T').write_text(scalar('T', ('[0 0 0 1 0 0 0]', 'uniform %r' % Tg),
                                [('impactWall', 'type fixedValue;\n        value uniform %r;' % Tw),
                                 ('top', 'type fixedValue;\n        value uniform %r;' % Tg),
                                 ('sideWalls', 'type fixedValue;\n        value uniform %r;' % Tg)]))
(out / '0/p').write_text(scalar('p', ('[1 -1 -2 0 0 0 0]', 'uniform 101325'), [(p, zg) for p in P]))
(out / '0/U').write_text(scalar('U', ('[0 1 -1 0 0 0 0]', 'uniform (0 0 0)'),
                                [(p, 'type fixedValue;\n        value uniform (0 0 0);') for p in P], 'volVectorField'))
(out / '0/Tp').write_text(scalar('Tp', ('[0 0 0 1 0 0 0]', lst(Tg)), [(p, zg) for p in P]))
(out / '0/epsilonS').write_text(scalar('epsilonS', ('[0 0 0 0 0 0 0]', lst(0.0)), [(p, zg) for p in P]))
(out / '0/theta').write_text(scalar('theta', ('[0 2 -2 0 0 0 0]', 'uniform 0'), [(p, zg) for p in P]))
(out / '0/Us').write_text(scalar('Us', ('[0 1 -1 0 0 0 0]', lstv()),
                                 [(p, 'type fixedValue;\n        value uniform (0 0 0);') for p in P], 'volVectorField'))
(out / '0/solid').mkdir()
(out / '0/solid/T').write_text(hdr('volScalarField', '0/solid', 'T') +
    'dimensions [0 0 0 1 0 0 0];\ninternalField uniform %r;\nboundaryField { solidInterface { type fixedGradient; '
    'gradient uniform 0; value uniform %r; } back { type zeroGradient; } sideWalls { type zeroGradient; } }\n' % (Tw, Tw))
shutil.copyfile(tpl / '0/thermalExchangeState', out / '0/thermalExchangeState')

# drop: centre of the middle column, centre just above the wall
c = n // 2
x = (c + 0.5) * L
cell = c * n + c
z = spec.get('z0', 0.1287 * D)
mass = rho * math.pi / 6 * D ** 3
write_restart(out / '0/gpuResidentStrictParticles.dat', x, x, z, -V, spec['Tp'], D, mass, cell, spec.get('bits', 32))

# particle properties
pp = (out / 'constant/particleProperties').read_text()
s = spec['solid']
rep = {'rhoS': rho, 'dS': D, 'dMin': D, 'dMax': D, 'parcelMass': mass,
       'injectionParcelMass': mass, 'legacyRestartParcelMass': mass, 'gpuResidentInjectionTp': spec['Tp'],
       'contactAngleDegree': spec['theta'], 'wallDensity': s['rho'], 'wallSpecificHeat': s['Cp'],
       'wallThermalConductivity': s['k']}
lines = pp.splitlines()
OBSOLETE = ('sommerfeldThreshold', 'pinningThicknessFraction', 'particleRho', 'particleCp', 'solidDensity', 'solidSpecificHeat', 'meltingTemperature', 'mushyRange', 'latentHeat')
lines = [l for l in lines if (l.split() or [''])[0] not in OBSOLETE]
models = [i for i, line in enumerate(lines) if line.strip().startswith('wallInteractionModel ')]
if len(models) != 1:
    raise ValueError("Need one wallInteractionModel in the template")
lines[models[0]] = '    wallInteractionModel coldWall1D;'
for key, val in rep.items():
    hit = [i for i, l in enumerate(lines) if l.strip().startswith(key + ' ')]
    assert len(hit) == 1, (key, hit)
    ind = lines[hit[0]][:len(lines[hit[0]]) - len(lines[hit[0]].lstrip())]
    lines[hit[0]] = '%s%s %r;' % (ind, key, val)
(out / 'constant/particleProperties').write_text('\n'.join(lines) + '\n')

sr = (out / 'constant/solidRegionProperties').read_text()
for key, val in (('rho', s['rho']), ('Cp', s['Cp']), ('kappa', s['k'])):
    old = [l for l in sr.splitlines() if l.strip().startswith(key + ' {type constant;')]
    assert len(old) == 1, key
    sr = sr.replace(old[0], '        %s {type constant; value %r;}' % (key, val))
if sr.count('solidRegion solid;') == 0:      # template not yet renamed (repository graphite case)
    assert sr.count('solidRegion graphite;') == 1 and sr.count('solidPatch graphiteInterface;') == 1
    sr = sr.replace('solidRegion graphite;', 'solidRegion solid;').replace('solidPatch graphiteInterface;', 'solidPatch solidInterface;')
(out / 'constant/solidRegionProperties').write_text(sr)

cd = (out / 'system/controlDict').read_text().splitlines()
for key in ('endTime', 'deltaT', 'writeInterval', 'maxDeltaT'):
    val = spec['deltaT'] if key == 'maxDeltaT' else spec[key]
    hit = [i for i, l in enumerate(cd) if l.startswith(key + ' ')]
    assert len(hit) == 1, key
    cd[hit[0]] = '%s %r;' % (key, val)
(out / 'system/controlDict').write_text('\n'.join(cd) + '\n')
(out / 'case.json').write_text(json.dumps(spec, indent=1))
print(out, 'cells', N, 'parcel mass', mass)
