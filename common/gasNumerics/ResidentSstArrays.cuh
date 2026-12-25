#pragma once
#include <cstddef>

namespace ugkwp {

template<class State,class Operation>
inline void visitSstArrays(State& state,Operation apply)
{
    const auto nc=std::size_t(state.nCells),nf=std::size_t(state.nFaces);
    apply(state.rhoK,nc,"cudaMalloc SST rhoK");
    apply(state.rhoOmega,nc,"cudaMalloc SST rhoOmega");
    apply(state.rhoKInitial,nc,"cudaMalloc SST rhoKInitial");
    apply(state.rhoOmegaInitial,nc,"cudaMalloc SST rhoOmegaInitial");
    apply(state.k,nc,"cudaMalloc SST k");
    apply(state.omega,nc,"cudaMalloc SST omega");
    apply(state.sstWallDistance,nc,"cudaMalloc SST wallDistance");
    apply(state.sstF1,nc,"cudaMalloc SST F1");
    apply(state.sstF2,nc,"cudaMalloc SST F2");
    apply(state.gradKX,nc,"cudaMalloc SST gradKX");
    apply(state.gradKY,nc,"cudaMalloc SST gradKY");
    apply(state.gradKZ,nc,"cudaMalloc SST gradKZ");
    apply(state.gradOmegaX,nc,"cudaMalloc SST gradOmegaX");
    apply(state.gradOmegaY,nc,"cudaMalloc SST gradOmegaY");
    apply(state.gradOmegaZ,nc,"cudaMalloc SST gradOmegaZ");
    apply(state.sstPhiRhoK,nf,"cudaMalloc SST phiRhoK");
    apply(state.sstPhiRhoOmega,nf,"cudaMalloc SST phiRhoOmega");
    apply(state.sstWallOwnerFace,nc,"cudaMalloc SST wall owners");
    apply(state.sstBoundaryTreatment,nf-state.nInternalFaces,"cudaMalloc SST face treatment");
    apply(state.sstBoundaryKMode,nf,"cudaMalloc SST boundaryKMode");
    apply(state.sstBoundaryOmegaMode,nf,"cudaMalloc SST boundaryOmegaMode");
    apply(state.sstBoundaryK,nf,"cudaMalloc SST boundaryK");
    apply(state.sstBoundaryOmega,nf,"cudaMalloc SST boundaryOmega");
}
}
