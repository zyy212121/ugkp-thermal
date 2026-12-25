#pragma once
#include "../GpuPrecisionTypes.H"
#include <cmath>
namespace ugkp::exchange {
#ifdef __CUDACC__
__host__ __device__
#endif
inline GpuReal carrierNormalFromSweptFace(GpuReal massRate,GpuReal area,GpuReal density,
    double sweptVolume,double interval)
{
    return massRate/(area*density)+GpuReal(sweptVolume/(interval*double(area)));
}

template<class Gas>
#ifdef __CUDACC__
__host__ __device__
#endif
inline GpuReal movingCarrierNormal(const Gas& s,int f,int owner,int peer)
{
    const auto& g=s.gasGeometry;
    const GpuReal w=std::fmin(GpuReal(1),std::fmax(GpuReal(0),s.faceWeight[f]));
    const GpuReal rho=std::fmax(s.rhoMin,w*s.rho[owner]+(GpuReal(1)-w)*s.rho[peer]);
    return carrierNormalFromSweptFace(s.gasPhiRho[f],s.magSf[f],rho,g.faceSweptVolume[f],g.interval);
}
}
