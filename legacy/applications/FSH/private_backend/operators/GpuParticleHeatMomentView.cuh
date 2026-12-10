#pragma once


struct ParticleGasHeatMoments
{
    GPU_OPERATOR_REAL mass, px, py, pz, diameter, enthalpy;
};
template<class State>
__device__ ParticleGasHeatMoments particleCellHeatMoments(const State& s,int c)
{return {s.momRhoP[c],s.momRhoUPx[c],s.momRhoUPy[c],s.momRhoUPz[c],s.momRhoPD[c],s.momRhoHpP[c]};}
