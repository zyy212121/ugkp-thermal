#pragma once
#include "CompensatedArithmetic.H"
#include "../GpuPrecisionTypes.H"
#include "scalarField.H"

namespace ugkp::gpu {
// Use the same OpenFOAM interface coefficients and native patch exchange as A*p.
// Split its native scalar result before returning across the GPU precision boundary.
template<class Context>
void foamInterfaceProductPair(void* data,const GpuReal* high,const GpuReal* low,
    GpuReal* productHigh,GpuReal* productLow,int){
    auto& context=*static_cast<Context*>(data);
    const auto apply=[&](const GpuReal* x){
        for(int c:context.cells){context.input[c]=x[c];context.output[c]=0;}
        context.equation.initMatrixInterfaces(context.equation.boundaryCoeffs(),context.interfaces,
            context.input,context.output,0);
        context.equation.updateMatrixInterfaces(context.equation.boundaryCoeffs(),context.interfaces,
            context.input,context.output,0);
    };
    apply(high);
    for(int c:context.cells){
        productHigh[c]=GpuReal(context.output[c]);
        productLow[c]=GpuReal(context.output[c]-Foam::scalar(productHigh[c]));
    }
    apply(low);
    for(int c:context.cells){
        const GpuReal leading=GpuReal(context.output[c]);
        CompensatedValue<GpuReal> value{productHigh[c],productLow[c]};
        value.add(leading);
        value.add(GpuReal(context.output[c]-Foam::scalar(leading)));
        productHigh[c]=value.high;productLow[c]=value.low;
    }
}
}
