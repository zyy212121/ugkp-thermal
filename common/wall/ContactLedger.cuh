#pragma once
#include "../gpu/CompensatedArithmetic.H"

namespace ugkp::gpu {
// Particle ledgers store the rounding remainder immediately after the face array.
// A contacting parcel is booked once, using its change in stored nodal enthalpy.
template<class Real>
__device__ inline void addContactLedger(Real* field,int stride,int face,Real heat){
    if(heat==Real(0))return;
    const Real before=atomicAdd(field+face,heat);
    const Real after=before+heat;
    const Real remainder=std::fabs(before)>=std::fabs(heat)
        ? (before-after)+heat : (heat-after)+before;
    if(remainder!=Real(0))atomicAdd(field+stride+face,remainder);
}

template<bool Lens,class Wall,class Real>
__device__ inline void recordContactOutput(const Wall& wall,int face,Real heat){
    if(!wall.particleContactOutput)return;
    auto* field=wall.particleContactOutput+(Lens?2*size_t(wall.nFaces):0);
    addContactLedger(field,wall.nFaces,face,heat);
}

template<class Real>
__device__ inline CompensatedValue<Real> contactLedgerValue(const Real* field,int stride,int face){
    return CompensatedValue<Real>{field[face],0}.shifted(field[stride+face]);
}

template<class Real>
__device__ inline void foldContactLedger(Real* field,int stride,int face){
    const auto value=contactLedgerValue(field,stride,face);
    field[face]=value.high;
    field[stride+face]=value.low;
}
}
