#pragma once
#include "GpuParticleCaloric.H"
namespace ugkwp {
#if defined(__CUDACC__)
#define UGKP_CALORIC_RESPONSE_HD __host__ __device__
#else
#define UGKP_CALORIC_RESPONSE_HD
#endif
struct ParticleHeatSegment {
    GpuReal lower=-GPU_REAL_MAX,upper=GPU_REAL_MAX,curvature=GPU_R(0);
};
struct ParticleCaloricHeatResponse {
    ParticleCaloric law;
    GpuReal initialTemperature,fraction,minimumTemperature,maximumTemperature;

    UGKP_CALORIC_RESPONSE_HD ParticleHeatSegment segment(GpuReal gasTemperature)const noexcept {
        ParticleHeatSegment out;
        if(fraction==GPU_R(0))return out;
        if(!(fraction>GPU_R(0))||!std::isfinite(fraction)){
            out.lower=out.upper=gasTemperature;return out;
        }
        const GpuReal delta=fraction*(gasTemperature-initialTemperature);
        const bool active=delta>minimumTemperature-initialTemperature
            &&delta<maximumTemperature-initialTemperature;
        const GpuReal endpoint=initialTemperature+delta;
        if(active&&endpoint>ParticleCaloric::liquidMin&&endpoint<ParticleCaloric::liquidMax
            &&endpoint>law.liquidus())
            out.curvature=ParticleCaloric::liquidSlope*fraction*fraction;
        const GpuReal cuts[6]={minimumTemperature,maximumTemperature,ParticleCaloric::liquidMin,ParticleCaloric::liquidMax,
            law.solidus(),law.liquidus()};
        for(int k=0;k<6;++k){

            if(k>=2&&!active)continue;
            const GpuReal offset=(cuts[k]-initialTemperature)/fraction;
            const GpuReal cut=initialTemperature+offset;
            if(!std::isfinite(cut))continue;
            const GpuReal margin=GPU_R(16)*GPU_REAL_EPSILON
                *(std::fabs(initialTemperature)+std::fabs(offset)+std::fabs(gasTemperature)+GPU_R(1));
            if(gasTemperature<cut)out.upper=std::fmin(out.upper,cut-margin);
            else out.lower=std::fmax(out.lower,cut+margin);
        }
        return out;
    }

    UGKP_CALORIC_RESPONSE_HD void operator()(GpuReal gasTemperature,
        GpuReal& specificHeat,GpuReal& derivative)const noexcept {
        const GpuReal rawDelta=fraction*(gasTemperature-initialTemperature);
        const GpuReal lower=minimumTemperature-initialTemperature;
        const GpuReal upper=maximumTemperature-initialTemperature;
        const GpuReal delta=rawDelta<lower?lower:(rawDelta>upper?upper:rawDelta);
        specificHeat=law.enthalpyIncrement(initialTemperature,delta);
        derivative=rawDelta<lower || rawDelta>upper?GPU_R(0):
            fraction*law.enthalpyDerivative(initialTemperature+delta);
    }
};
#undef UGKP_CALORIC_RESPONSE_HD
}
