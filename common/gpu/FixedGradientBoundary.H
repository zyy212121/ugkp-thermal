#pragma once
#include "../GpuPrecisionTypes.H"
#include "CompensatedArithmetic.H"
#include <limits>

namespace ugkp::gpu {

#ifdef __CUDACC__
#define UGKP_FIXED_GRADIENT_HD __host__ __device__
#else
#define UGKP_FIXED_GRADIENT_HD
#endif

template<class Real>
UGKP_FIXED_GRADIENT_HD inline Real prescribedHeatFluxChange(CompensatedValue<Real> conductivity,
    CompensatedValue<Real> applied,CompensatedValue<Real> gradient,Real prescribed){
    const Real scale=std::fmax(Real(1),std::fmax(std::fabs(prescribed),std::fabs(conductivity.times(gradient).high)));
    return std::fabs(conductivity.minus(applied).times(gradient).high)/scale;
}

template<class Real>
UGKP_FIXED_GRADIENT_HD inline Real prescribedHeatFluxChange(Real conductivity,Real applied,Real gradient,Real prescribed){
    return prescribedHeatFluxChange(CompensatedValue<Real>{conductivity,0},{applied,0},{gradient,0},prescribed);
}

struct FixedGradientFace {
    using Pair=CompensatedValue<GpuReal>;
    Pair temperature,previousTemperature;
    Pair conductivity,appliedConductivity,gradient,temperatureJump;

    static Pair fromHost(double v){
        const auto high=static_cast<GpuReal>(v);
        return {high,static_cast<GpuReal>(v-high)};
    }
    static double toHost(Pair v){return double(v.high)+double(v.low);}

    UGKP_FIXED_GRADIENT_HD void prescribe(GpuReal heat,GpuReal area,GpuReal interval){
        appliedConductivity=conductivity;
        gradient=Pair{heat,0}.dividedBy(Pair{area,0}.times(interval).times(appliedConductivity));
    }
    UGKP_FIXED_GRADIENT_HD Pair faceValue(Pair cell,GpuReal weight) const{
        auto value=temperatureJump;value.addProduct(weight,cell);return value;
    }
    UGKP_FIXED_GRADIENT_HD void publish(Pair value){
        previousTemperature=temperature;temperature=value;
    }
    UGKP_FIXED_GRADIENT_HD GpuReal temperatureChange() const{
        const GpuReal scale=std::fmax(GpuReal(1),std::fmax(std::fabs(temperature.high),std::fabs(previousTemperature.high)));
        return std::fabs(temperature.minus(previousTemperature).high)/scale;
    }
    UGKP_FIXED_GRADIENT_HD Pair conductiveFlux() const{return conductivity.times(gradient);}
    UGKP_FIXED_GRADIENT_HD GpuReal fluxChange(GpuReal prescribed) const{
        return prescribedHeatFluxChange(conductivity,appliedConductivity,gradient,prescribed);
    }
};

struct FixedGradientBoundary {
    const int* selected=nullptr;
    FixedGradientFace* faces=nullptr;
    int count=0;
    GpuReal* published=nullptr;
    const GpuReal* gradientEnergy=nullptr;
    UGKP_FIXED_GRADIENT_HD FixedGradientFace* face(int b) const{
        return faces&&b>=0&&b<count&&selected[b]?faces+b:nullptr;
    }
};

}
#undef UGKP_FIXED_GRADIENT_HD
