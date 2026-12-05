"""Build-only adapter for the archived fixed-temperature one-drop FSH experiment."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import shutil
from stage_build import replace_one, patch_recoil_area

def materialize(archive, destination, items):
    archive=archive.resolve()
    destination=destination.resolve()
    if archive==destination or archive in destination.parents or destination in archive.parents:
        raise ValueError("The archive and generated directory must be independent")
    manifest={}
    for item in items:
        for f in sorted((archive/item).rglob('*')):
            rel=f.relative_to(archive)
            if not f.is_file() or any(x in rel.parts for x in ('tests','devtools','tools','build','build_logs')):
                continue
            target=destination/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            data=f.read_bytes()
            if len(data)<360 and data.strip().startswith((b'../',b'./')) and b'\n' not in data.strip():
                pointer=data.decode().strip()
                real=(f.parent/pointer).resolve()
                if not real.is_file() or archive not in real.parents:
                    raise ValueError(f'Invalid archive pointer: {rel} -> {pointer}')
                if target.is_symlink():
                    target.unlink()
                if target.exists():
                    raise ValueError(f'Occupied materialization target {target}')
                target.symlink_to(pointer)
            else:
                target.write_bytes(data.replace(b'\r\n',b'\n'))
            manifest[str(rel)]=hashlib.sha256(data).hexdigest()
    return manifest

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('archive',type=Path)
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    dest=args.out/'source'
    if dest.exists():
        raise ValueError(f'Use an empty build destination: {dest}')
    digest=materialize(args.archive,dest,['common','gpu','applications/FSH'])
    (args.out/'archive-sha256.json').write_text(json.dumps(digest,indent=2)+'\n')
    for f in dest.rglob('*'):
        if f.is_symlink() and not f.exists():
            raise ValueError(f'Missing linked FSH dependency: {f}')
    header=dest/'common/wall/GpuFiniteWallContact.H'
    shutil.copyfile(Path(__file__).with_name('LegacyRecoilFixture.H'),header.with_name('LegacyRecoilFixture.H'))
    shared=Path(__file__).resolve().parents[3]/'common/wall/ColdWallRecoil.H'
    closure=header.with_name('ColdWallRecoil.H')
    shutil.copyfile(shared,closure)
    for name in ('LegacyRecoilFixture.H','ColdWallRecoil.H'):
        (dest/'applications/FSH/thermal'/name).symlink_to('../../../common/wall/'+name)
    anchor='#include "GpuWallInterfaceHeat.H"'
    replace_one(header,anchor,anchor+'\n#include "ColdWallRecoil.H"\n#include "LegacyRecoilFixture.H"')
    replace_one(header, 'const double normalSpeedMps,\n    const double contactAngleCosine\n)',
                'const double normalSpeedMps,\n    const double contactAngleCosine, const bool coldWall1D = false,\n'
                '    const ColdWallContactCooling<double>& cooling = {}\n)')
    replace_one(header, 'const double spreadingDuration =', 'double spreadingDuration =')
    replace_one(header, 'const double recoilDuration =', 'double recoilDuration =')
    area = '    const double maximumArea =\n        (finiteContactPi/4.0)*beta*beta*diameterM*diameterM;\n'
    replace_one(header, area, '')
    replace_one(header, '    const double duration = spreadingDuration + recoilDuration;', area + """
    if (coldWall1D && coldWallValidation::data().law == coldWallValidation::Controls::coupled)
    {
        const auto times = coldWallContactTimes
        (
            capillaryTime, maximumArea, diameterM, normalSpeedMps, recoilDuration,
            contactAngleCosine, ohnesorge, material,
            aluminaMolarMassKgMol, 9743.0, cooling
        );
        spreadingDuration = times.spreading;
        recoilDuration = times.recoil;
    }
    else if (coldWall1D && coldWallValidation::data().law == coldWallValidation::Controls::axial)
    {
        recoilDuration = coldWallValidation::axialFloorDuration(recoilDuration, capillaryTime, beta);
    }
    const double duration = spreadingDuration + recoilDuration;""")
    anchor='const double normalizedAge,\n    const double peakTimeFraction\n)'
    replace_one(header,anchor,anchor.replace('peakTimeFraction\n','peakTimeFraction,\n    const double maximumArea = 0., const double diameter = 0., const bool coldWall1D = false\n'))
    block=header.read_text()
    first=block.index('inline double normalizedKinematicArea')
    last=block.index('inline double normalizedEffectiveArea',first)
    segment=block[first:last]
    assert segment.count('return cosine*cosine;')==2
    for phase in ('theta', 'y'):
        anchor=f'const double cosine = ::cos(0.5*finiteContactPi*{phase});'
        start=segment.index(anchor)
        segment=segment[:start]+f'if (coldWall1D) return coldWallRecoilArea({phase}, maximumArea, diameter);\n    '+segment[start:]
    header.write_text(block[:first]+segment+block[last:])
    patch_recoil_area(header)
    cu=dest/'applications/FSH/private_backend/GpuResidentStrict.cu'
    tag='Foam::gpuThermal::particleWallSolidifyingDeposition'
    anchor = '            const Foam::gpuThermal::FiniteWallContactImpact finiteImpact ='
    replace_one(cu, anchor, '''            Foam::gpuThermal::ColdWallContactCooling<double> cooling;
            if (wallInteractionType == ''' + tag + ''' && s.particleWallHeatTransferEnabled != 0)
            {
                const auto& wall = s.coldWallSolidificationParameters;
                const double effusivity = s.particleWallEffusivityByFace
                  ? s.particleWallEffusivityByFace[globalFaceId]
                  : sqrt(s.particleWallDensityKgM3*s.particleWallSpecificHeatJkgK*s.particleWallConductivityWmK);
                cooling =
                {
                    s.gasBoundaryT[globalFaceId], effusivity,
                    s.particleWallReflectionHeatTransferEfficiency*s.particleWallContactAreaScale[globalFaceId],
                    wall.interfaceResistanceM2KW, wall.meltingTemperatureK, wall.latentHeatJkg, wall.solidDensityKgM3,
                    wall.wallTransientResistance != 0
                };
            }
''' + anchor)
    replace_one(cu,'normalSpeed,\n                    s.particleWallContactAngleCosine',
                    'normalSpeed,\n                    s.particleWallContactAngleCosine, wallInteractionType == '+tag+', cooling')
    for age in ('age/duration','contactAge/duration','theta1'):
        condition='wallInteractionType' if age=='theta1' else 's.particleStuckCandidateMask[faceI]'
        anchor=age+', peakTimeFraction\n'
        replace_one(cu,anchor,age+', peakTimeFraction, maximumArea, s.pd[i], '+condition+' == '+tag+'\n')
    cold=dest/'common/wall/GpuColdWall1DDevice.cuh'
    replace_one(cold,'ageMid/duration,\n                    peakTimeFraction',
                     'ageMid/duration, peakTimeFraction, maximumArea, s.pd[i], true')
    anchor='cudaError_t err = cudaFree(nullptr);'
    replace_one(cu,anchor,'if (!coldWallValidation::loadControls()) { setLastErrorText("missing or invalid isolated drop inputs"); return 1; }\n    '+anchor)
    replace_one(cu,'if (gasDragModelActive(s.dragModelId))','if constexpr (false)')
    src=cu.read_text()
    for function in ('accumulatePoissonPoolParticlesByCellKernel','accumulateParticlePoolAtomicKernel','accumulateCsrSplitLogicalPoolParticle'):
        pattern=r'((?:__global__ void |__device__ __forceinline__ void )'+function+r'\b\s*\([^{}]*?\)\s*\{)'
        src,n=re.subn(pattern,r'\1\n    return;',src)
        if n!=1:
            raise ValueError(f'Unrecognized collision pool kernel {function}')
    cu.write_text(src)
    anchor='        if (detach)\n'
    replace_one(cu,anchor,'''        printf("COLDWALL_STEP %.17g %d %.17g %.17g %.17g %.17g %.17g %d %d\\n",
            age1, int(wallStateAtStepStart), maximumArea, kinematicArea, frozenArea,
            damageArea, effectiveContactArea, int(detach), int(enterLongDeposit));
'''+anchor)
    print(dest,flush=True)

if __name__=='__main__':
    main()
