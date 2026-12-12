#pragma once
#include "configuration/InputValues.H"
#include "wedgePolyPatch.H"
#include "symmetryPolyPatch.H"
#include "symmetryPlanePolyPatch.H"
#include "emptyPolyPatch.H"

namespace chmt { namespace io {
inline void readSolidMechanics(const Foam::dictionary& input,const Foam::fvMesh& solid,ModelConfig& model) {
    auto& policy=model.physics.meshMotion;
    // A dormant expansion submodel must neither read supports nor collect gas loads.
    policy.elastic=policy.gasLoads=false;
    if(!hasThermalExpansion(policy.policy))return;
    const auto& motion=input.subDict("meshMotion");
    if(!motion.found("solidMechanics"))return;
    const auto& d=motion.subDict("solidMechanics");
    auto& options=model.solidMechanics;
    options.youngModulus=readNumber(d,"youngModulus");
    options.poissonRatio=readNumber(d,"poissonRatio");
    require(finite(options.youngModulus)&&options.youngModulus>0&&options.poissonRatio>-1&&options.poissonRatio<0.5,
        "solidMechanics requires youngModulus > 0 Pa and -1 < poissonRatio < 0.5");
    policy.elastic=true;
    policy.gasLoads=flag(d,"gasLoads",false);
    const auto& patches=solid.boundaryMesh();
    options.boundaries.resize(patches.size());
    using Support=MechanicalBoundary::Support;
    for(const auto& patch:patches){
        auto& bc=options.boundaries[patch.index()];
        bc.geometricSymmetry=Foam::isA<Foam::wedgePolyPatch>(patch)||Foam::isA<Foam::symmetryPolyPatch>(patch)
            ||Foam::isA<Foam::symmetryPlanePolyPatch>(patch);
        if(bc.geometricSymmetry||Foam::isA<Foam::emptyPolyPatch>(patch))bc.support=Support::Roller;
    }
    if(!d.found("patches"))return;
    const auto& rules=d.subDict("patches");
    for(const auto& name:rules.toc()){
        const int id=patches.findPatchID(name);
        require(id>=0,"unknown solid mechanical patch "+std::string(name));
        const auto& spec=rules.subDict(name);
        auto& bc=options.boundaries[id];
        const auto type=text(spec,"type");
        require(type=="free"||type=="fixed"||type=="roller","mechanical support must be free, fixed or roller");
        require(type!="free"||bc.support!=Support::Roller,"geometric symmetry cannot be released");
        bc.support=type=="fixed"?Support::Fixed:type=="roller"?Support::Roller:Support::Free;
        bc.traction=readVector(spec,"traction");
        bc.pressure=readNumber(spec,"pressure",0);
        require(finite(bc.traction)&&finite(bc.pressure),"nonfinite mechanical traction or pressure");
    }
}
}}
