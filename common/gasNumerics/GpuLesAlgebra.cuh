#include "GpuPrecisionTypes.H"
#ifndef UGKWP_GPU_LES_ALGEBRA_CUH
#define UGKWP_GPU_LES_ALGEBRA_CUH

#include <cmath>

#if defined(__CUDACC__)
#define UGKWP_LES_HD __host__ __device__ __forceinline__
#else
#define UGKWP_LES_HD inline
#endif

namespace ugkwp
{

UGKWP_LES_HD GpuReal smagorinskyNut
(
    const GpuReal coefficient,
    const GpuReal delta,
    const GpuReal deviatoricStrainSquared
)
{
    return
        coefficient*coefficient*delta*delta
       *std::sqrt(std::fmax(GPU_R(2.0)*deviatoricStrainSquared, GPU_R(0.0)));
}

struct WaleTerms
{
    GpuReal numerator;
    GpuReal denominator;
};

UGKWP_LES_HD WaleTerms waleTerms
(
    const GpuReal symmetricGradientSquared,
    const GpuReal tracelessSquaredGradientSquared
)
{
    const GpuReal s2 = std::fmax(symmetricGradientSquared, GPU_R(0.0));
    const GpuReal sd2 = std::fmax(tracelessSquaredGradientSquared, GPU_R(0.0));
    return {std::pow(sd2, GPU_R(1.5)),
        std::pow(s2, GPU_R(2.5)) + std::pow(sd2, GPU_R(1.25))};
}

UGKWP_LES_HD GpuReal waleNutFromTerms
(
    const GpuReal coefficient,
    const GpuReal delta,
    const GpuReal gradientScale,
    const WaleTerms terms,
    const GpuReal small
)
{
    if (gradientScale == GPU_R(0.0)) return GPU_R(0.0);

    GpuReal scaledSmall = small;
    for (int i = 0; i < 5; ++i) scaledSmall /= gradientScale;
    if (!(terms.denominator > scaledSmall)) return GPU_R(0.0);

    int ce = 0, de = 0, ge = 0, re = 0;
    const GpuReal cm = std::frexp(coefficient, &ce);
    const GpuReal dm = std::frexp(delta, &de);
    const GpuReal gm = std::frexp(gradientScale, &ge);
    const GpuReal rm = std::frexp(terms.numerator/terms.denominator, &re);
    return std::ldexp((cm*cm)*(dm*dm)*(gm*rm), 2*ce + 2*de + ge + re);
}

UGKWP_LES_HD GpuReal waleNut
(
    const GpuReal coefficient,
    const GpuReal delta,
    const GpuReal symmetricGradientSquared,
    const GpuReal tracelessSquaredGradientSquared,
    const GpuReal small
)
{

    const GpuReal s2 = std::fmax(symmetricGradientSquared, GPU_R(0.0));
    const GpuReal sd2 = std::fmax(tracelessSquaredGradientSquared, GPU_R(0.0));
    const GpuReal gradientScale = std::fmax(std::sqrt(s2), std::sqrt(std::sqrt(sd2)));
    if (gradientScale == GPU_R(0.0)) return GPU_R(0.0);
    const GpuReal scaledS2 = (s2/gradientScale)/gradientScale;
    const GpuReal scaledSd2 = ((sd2/gradientScale)/gradientScale)
        /gradientScale/gradientScale;
    return waleNutFromTerms(coefficient, delta, gradientScale,
        waleTerms(scaledS2, scaledSd2), small);
}

}

#undef UGKWP_LES_HD

#endif
