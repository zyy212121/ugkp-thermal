import argparse
import importlib.util
from pathlib import Path
import shutil

def replace_one(path, old, new):
    src=path.read_text()
    if src.count(old)!=1:
        raise RuntimeError(f"Legacy drop build adapter does not match {path}: {old[:80]}")
    path.write_text(src.replace(old,new))

def instrument_recoil(impact, area):
    match = "coldWall1D && weber > GPU_R(0)"
    replace_one(impact, match, match + " && coldWallValidation::data().law == coldWallValidation::Controls::coupled")
    coupled = "coldWall1D && maximumArea > GPU_R(0)"
    replace_one(impact, coupled, coupled + " && coldWallValidation::data().law == coldWallValidation::Controls::coupled")
    end = "    const GpuTime duration = spreadingDuration + recoilDuration;"
    replace_one(impact, end, """    if (coldWall1D && coldWallValidation::data().law == coldWallValidation::Controls::axial)
    {
        recoilDuration = coldWallValidation::axialFloorDuration(recoilDuration, capillaryTime, beta);
    }
""" + end)
    patch_recoil_area(area)

def patch_recoil_area(area):
    for phase in ("theta", "y"):
        find=f"if (coldWall1D) return coldWallRecoilArea({phase}, maximumArea, diameter);"
        replace_one(area, find, f"""if (coldWall1D && coldWallValidation::data().law != coldWallValidation::Controls::original)
    {{
        if (coldWallValidation::data().law == coldWallValidation::Controls::axial)
            return coldWallValidation::axialFloorArea(std::cos(decltype({phase})(0.5)*finiteContactPi*{phase}), maximumArea, diameter);
        return coldWallRecoilArea({phase}, maximumArea, diameter);
    }}""")


def stage(root, dest):
    root=root.resolve()
    dest=dest.resolve()
    if dest==root or root in dest.parents or dest in root.parents:
        raise ValueError("Build destination must be outside the maintained source")
    dest.mkdir(parents=True,exist_ok=True)
    spec=importlib.util.spec_from_file_location("materializer",root/"tool/precision/materialize_sources.py")
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    selected={r:root/r for r in mod.archive_inputs(root)}
    overlay=root/'precision/fp32'
    if not (overlay/'common/GpuPrecisionTypes.H').is_file():
        raise ValueError("Missing FP32 field precision overlay")
    selected.update({r:overlay/r for r in mod.archive_inputs(overlay)})
    for name, origin in selected.items():
        if name.parts[:2]==('legacy','validation'): continue
        mod.copy_one(origin,dest/name)
    (dest/'common/PrecisionBuild.H').write_text('#pragma once\nnamespace ugkp { namespace precision { inline constexpr int compiledBits = 32; inline constexpr const char* policy="fp32-v1"; }}\n')
    assets=Path(__file__).resolve().parent
    common=dest/'common'
    shutil.copyfile(assets/'LegacyRecoilFixture.H',common/'wall/LegacyRecoilFixture.H')
    impact=common/'wall/FiniteWallContactImpact.H'
    replace_one(impact,'#include "wall/GpuCapillaryDetachment.H"','#include "wall/GpuCapillaryDetachment.H"\n#include "LegacyRecoilFixture.H"')
    replace_one(impact,'const AluminaLiquidProperties material = liquidAluminaProperties(particleTemperatureK);','auto material = liquidAluminaProperties(particleTemperatureK);\n    material.surfaceTensionNM *= coldWallValidation::data().sigmaScale;\n    material.viscosityPaS *= coldWallValidation::data().muScale;')
    instrument_recoil(impact, common/'wall/GpuFiniteWallContact.H')
    owner=common/'thermal/GpuResidentStrict.cu'
    replace_one(owner,'cudaError_t err = cudaFree(nullptr);','if (!coldWallValidation::loadControls()) { setLastErrorText("missing or invalid isolated drop inputs"); return 1; }\n    cudaError_t err = cudaFree(nullptr);')
    relax=common/'GpuThermalParticleRelaxation.cuh'
    replace_one(relax,'if (gasDragModelActive(s.dragModelId))','if constexpr (false)')
    for filename, needle in [
        ('GpuCollisionPoolParticle.cuh','    if\n    (\n        i < 0'),
        ('GpuCollisionPoolAtomic.cuh','    DeviceState& s = *sp;')
    ]:
        path=common/filename
        replace_one(path, needle, '    return;\n'+needle)
    release=common/'operators/FiniteContactRelaxation.inl'
    replace_one(release,'        if (detach)\n', '''        printf("COLDWALL_STEP %.17g %d %.17g %.17g %.17g %.17g %.17g %d %d\\n",
            double(age1), int(wallStateAtStepStart), double(maximumArea), double(kinematicArea),
            double(frozenArea), double(damageArea), double(effectiveContactArea),
            int(detach), int(enterLongDeposit));
        if (detach)
''')
    print(dest,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    stage(args.source,args.destination)
