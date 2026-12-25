#pragma once
#include "GpuOperatorContract.cuh"
#include "gasStencilDiagnostics.cuh"
#include "GpuCellNeighbour.cuh"

template<int Width,class GasState>
__device__ __forceinline__ void orientSpeciesRows(
    const GasState& s,int first,int cell,int face,const bool (&flipped)[Width],
    GPU_OPERATOR_REAL (&value)[Width])
{
    constexpr int N=ugkwp::GasStateTraits<GasState>::speciesCount;
    if constexpr(N>2) {
        using R=GPU_OPERATOR_REAL;
        R minority=0;
        bool complement=false;
        #pragma unroll
        for(int j=0;j<Width;++j) {
            minority+=flipped[j]?R(0):value[j];
            complement|=flipped[j];
        }
        if constexpr(Width<N) {
            if(complement) {
                R outside=0;
                #pragma unroll 1
                for(int i=0;i<N-Width;++i) {
                    const int k=i<first?i:i+Width;
                    outside+=cell>=0?s.gasSpecies.rho[k*s.nCells+cell]
                        :s.gasSpecies.boundaryMassFraction[k*s.nFaces+face];
                }
                minority+=cell>=0?outside/s.rho[cell]:outside;
            }
        }
        #pragma unroll
        for(int j=0;j<Width;++j)
            if(flipped[j])value[j]=minority;
    }
}

template<int Width,class GasState>
__device__ __forceinline__ bool limitSpeciesRows(GasState& s,int c,int start,int count,
    int first,GPU_OPERATOR_REAL& joint)
{
    using R=GPU_OPERATOR_REAL;
    using Geometry=std::remove_cv_t<std::remove_reference_t<decltype(s.Cx[0])>>;
    constexpr int N=ugkwp::GasStateTraits<GasState>::speciesCount;
    const bool validate=N==2 || !first;
    R centre[Width],lower[Width],upper[Width];
    bool flipped[Width];
    #pragma unroll
    for(int row=0;row<Width;++row) {
        const int index=(first+row)*s.nCells+c;
        centre[row]=s.gasSpecies.rho[index]/s.rho[c];
        if(!gasProducerScalarValid(s,c,centre[row],30063))return false;
        flipped[row]=N>2 && centre[row]>R(.5);
    }
    orientSpeciesRows(s,first,c,-1,flipped,centre);
    #pragma unroll
    for(int row=0;row<Width;++row)
        lower[row]=upper[row]=centre[row];
    const bool limitNeighbours=s.gasLimiter!=0;
    if(limitNeighbours)for(int i=0;i<count;++i) {
        const int f=s.cellFaceId[start+i];
        if(validate) {
            if(!gasStencilFaceCouplingValid(s,c,f))return false;
            if((f<s.nInternalFaces || isPeriodicFace(s,f))
                && !gasStencilFaceCellsValid(s,c,f))return false;
        }
        const int nei=coupledFaceNeighbour(s,f);
        const int other=nei>=0 ? (c==s.faceOwner[f]?nei:s.faceOwner[f]) : -1;
        if(other<0 && (s.riemannBoundaryKind[f]!=0 || !s.gasSpecies.compositionBoundaryFixed[f]))continue;
        R adjacent[Width];
        #pragma unroll
        for(int row=0;row<Width;++row) {
            const int k=first+row;
            adjacent[row]=other>=0?s.gasSpecies.rho[k*s.nCells+other]/s.rho[other]
                :s.gasSpecies.boundaryMassFraction[k*s.nFaces+f];
            if(!gasProducerScalarValid(s,c,adjacent[row],30064))return false;
        }
        orientSpeciesRows(s,first,other,f,flipped,adjacent);
        #pragma unroll
        for(int row=0;row<Width;++row) {
            lower[row]=fmin(lower[row],adjacent[row]);
            upper[row]=fmax(upper[row],adjacent[row]);
        }
    }
    R gx[Width],gy[Width],gz[Width];
    #pragma unroll
    for(int row=0;row<Width;++row) {
        const int index=(first+row)*s.nCells+c;
        const R sign=flipped[row]?R(-1):R(1);
        gx[row]=sign*s.gasSpecies.gradX[index];
        gy[row]=sign*s.gasSpecies.gradY[index];
        gz[row]=sign*s.gasSpecies.gradZ[index];
    }
    for(int i=0;i<count;++i) {
        const int f=s.cellFaceId[start+i];
        if(!limitNeighbours && validate && !gasStencilFaceCouplingValid(s,c,f))return false;
        Geometry cx,cy,cz;periodicMappedCellCentre(s,f,c,cx,cy,cz);
        const R dx=R(s.faceCx[f]-cx),dy=R(s.faceCy[f]-cy),dz=R(s.faceCz[f]-cz);
        #pragma unroll
        for(int row=0;row<Width;++row) {
            const R q=centre[row];
            const R predicted=q+gx[row]*dx+gy[row]*dy+gz[row]*dz;
            if(!gasProducerScalarValid(s,c,predicted,30065))return false;
            if(limitNeighbours)updateConfiguredGasLimiter(s.gasLimiter,q,predicted,lower[row],upper[row],joint);
            if(s.gasLimiter!=1)updateBarthLimiter(q,predicted,R(0),R(1),joint);
        }
    }
    return true;
}

template<class GasState>
__device__ __forceinline__ bool limitGasGradients(GasState& s,int c,bool nativeRefinement)
{
    if constexpr (ugkwp::GasStateTraits<GasState>::speciesCount > 1)
        if(ugkwp::mixtureGasActive(s))
        {
            GPU_OPERATOR_REAL joint=GPU_OPERATOR_R(1.0);
            const int start=s.cellPlaneStart[c],count=s.cellPlaneCount[c];
            if(!gasStencilRangeValid(s,c,start,count))return false;
            constexpr int N=ugkwp::GasStateTraits<GasState>::speciesCount;
            if constexpr(N==2) {
                const int minor=s.gasSpecies.rho[c]>s.gasSpecies.rho[s.nCells+c]?1:0;
                if(!limitSpeciesRows<1>(s,c,start,count,minor,joint))return false;
            }else {
                constexpr int width=N<=8 ? N : 4;
                for(int first=0;first<N-N%width;first+=width)
                    if(!limitSpeciesRows<width>(s,c,start,count,first,joint))return false;
                if constexpr(N%width!=0)
                    if(!limitSpeciesRows<N%width>(s,c,start,count,N-N%width,joint))return false;
            }
            if(!gasProducerScalarValid(s,c,joint,30061))return false;
            s.gasSpecies.limiter[c]=clampRange(finiteOr(joint,GPU_OPERATOR_R(0.0)),GPU_OPERATOR_R(0.0),GPU_OPERATOR_R(1.0));
        }
    if(s.gasReconstruction!=1)return true;
    if (s.gasLimiter == 0)
    {
        s.gasGradientLimiterRho[c] = GPU_OPERATOR_R(1.0);
        s.gasGradientLimiterUx[c] = GPU_OPERATOR_R(1.0);
        s.gasGradientLimiterUy[c] = GPU_OPERATOR_R(1.0);
        s.gasGradientLimiterUz[c] = GPU_OPERATOR_R(1.0);
        s.gasGradientLimiterP[c] = GPU_OPERATOR_R(1.0);
        return true;
    }
    const GPU_OPERATOR_REAL gradients[]={s.gradRhoX[c],s.gradRhoY[c],s.gradRhoZ[c],
        s.gradUxX[c],s.gradUxY[c],s.gradUxZ[c],s.gradUyX[c],s.gradUyY[c],s.gradUyZ[c],
        s.gradUzX[c],s.gradUzY[c],s.gradUzZ[c],s.gradPx[c],s.gradPy[c],s.gradPz[c],
        s.gradTX[c],s.gradTY[c],s.gradTZ[c]};
    for(int k=0;k<18;++k)if(!gasProducerScalarValid(s,c,gradients[k],30066))return false;
    const GasPrimDevice qc = gasCellPrimitive(s,c);
    GPU_OPERATOR_REAL rMin = qc.rho, rMax = qc.rho;
    GPU_OPERATOR_REAL uxMin = qc.ux, uxMax = qc.ux;
    GPU_OPERATOR_REAL uyMin = qc.uy, uyMax = qc.uy;
    GPU_OPERATOR_REAL uzMin = qc.uz, uzMax = qc.uz;
    GPU_OPERATOR_REAL pMin = qc.p, pMax = qc.p;
    const int start = s.cellPlaneStart[c];
    const int count = s.cellPlaneCount[c];
    if(!gasStencilRangeValid(s,c,start,count))return false;
    for (int i = 0; i < count; ++i)
    {
        const int f = s.cellFaceId[start + i];
        if(!gasStencilFaceCouplingValid(s,c,f))return false;
        GasPrimDevice qf;
        if (f < s.nInternalFaces || isPeriodicFace(s, f))
        {
            if(!gasStencilFaceCellsValid(s,c,f))return false;
            const int own = s.faceOwner[f];
            const int nei = s.faceNeighbour[f];
            const int other = oppositeCellAcrossFace(c, own, nei);
            qf = gasCellPrimitive(s,other);
            if(!gasProducerScalarValid(s,c,s.Tgas[other],30067,true))return false;
            qf.T = clampMin
            (
                finiteOr(s.Tgas[other], qf.T),
                s.TgasMin
            );
        }
        else
        {
            qf = riemannFacePrimitiveForGradient(s, c, f,nativeRefinement);
        }
        if(!gasProducerScalarValid(s,c,qf.rho,30060)||!gasProducerScalarValid(s,c,qf.T,30119,true)
            ||!gasProducerScalarValid(s,c,qf.ux,30120)||!gasProducerScalarValid(s,c,qf.uy,30121)
            ||!gasProducerScalarValid(s,c,qf.uz,30122)||!gasProducerScalarValid(s,c,qf.p,30123))return false;
        rMin = fmin(rMin, qf.rho); rMax = fmax(rMax, qf.rho);
        uxMin = fmin(uxMin, qf.ux); uxMax = fmax(uxMax, qf.ux);
        uyMin = fmin(uyMin, qf.uy); uyMax = fmax(uyMax, qf.uy);
        uzMin = fmin(uzMin, qf.uz); uzMax = fmax(uzMax, qf.uz);
        pMin = fmin(pMin, qf.p); pMax = fmax(pMax, qf.p);
    }
    rMin = fmax(rMin, s.rhoMin);
    pMin = fmax(pMin, s.rhoMin);
    GPU_OPERATOR_REAL rhoLimiter = GPU_OPERATOR_R(1.0);
    GPU_OPERATOR_REAL uxLimiter = GPU_OPERATOR_R(1.0);
    GPU_OPERATOR_REAL uyLimiter = GPU_OPERATOR_R(1.0);
    GPU_OPERATOR_REAL uzLimiter = GPU_OPERATOR_R(1.0);
    GPU_OPERATOR_REAL pLimiter = GPU_OPERATOR_R(1.0);
    for (int i = 0; i < count; ++i)
    {
        const int f = s.cellFaceId[start + i];

        const GPU_OPERATOR_REAL dx = GPU_OPERATOR_R(s.faceCx[f] - s.Cx[c]);
        const GPU_OPERATOR_REAL dy = GPU_OPERATOR_R(s.faceCy[f] - s.Cy[c]);
        const GPU_OPERATOR_REAL dz = GPU_OPERATOR_R(s.faceCz[f] - s.Cz[c]);
        updateConfiguredGasLimiter(s.gasLimiter, qc.rho, qc.rho + s.gradRhoX[c]*dx + s.gradRhoY[c]*dy + s.gradRhoZ[c]*dz, rMin, rMax, rhoLimiter);
        updateConfiguredGasLimiter(s.gasLimiter, qc.ux, qc.ux + s.gradUxX[c]*dx + s.gradUxY[c]*dy + s.gradUxZ[c]*dz, uxMin, uxMax, uxLimiter);
        updateConfiguredGasLimiter(s.gasLimiter, qc.uy, qc.uy + s.gradUyX[c]*dx + s.gradUyY[c]*dy + s.gradUyZ[c]*dz, uyMin, uyMax, uyLimiter);
        updateConfiguredGasLimiter(s.gasLimiter, qc.uz, qc.uz + s.gradUzX[c]*dx + s.gradUzY[c]*dy + s.gradUzZ[c]*dz, uzMin, uzMax, uzLimiter);
        updateConfiguredGasLimiter(s.gasLimiter, qc.p, qc.p + s.gradPx[c]*dx + s.gradPy[c]*dy + s.gradPz[c]*dz, pMin, pMax, pLimiter);
    }
    const GPU_OPERATOR_REAL limiters[]={rhoLimiter,uxLimiter,uyLimiter,uzLimiter,pLimiter};
    for(int k=0;k<5;++k)if(!gasProducerScalarValid(s,c,limiters[k],30062))return false;
    s.gasGradientLimiterRho[c] =
        clampRange(finiteOr(rhoLimiter, GPU_OPERATOR_R(0.0)), GPU_OPERATOR_R(0.0), GPU_OPERATOR_R(1.0));
    s.gasGradientLimiterUx[c] =
        clampRange(finiteOr(uxLimiter, GPU_OPERATOR_R(0.0)), GPU_OPERATOR_R(0.0), GPU_OPERATOR_R(1.0));
    s.gasGradientLimiterUy[c] =
        clampRange(finiteOr(uyLimiter, GPU_OPERATOR_R(0.0)), GPU_OPERATOR_R(0.0), GPU_OPERATOR_R(1.0));
    s.gasGradientLimiterUz[c] =
        clampRange(finiteOr(uzLimiter, GPU_OPERATOR_R(0.0)), GPU_OPERATOR_R(0.0), GPU_OPERATOR_R(1.0));
    s.gasGradientLimiterP[c] =
        clampRange(finiteOr(pLimiter, GPU_OPERATOR_R(0.0)), GPU_OPERATOR_R(0.0), GPU_OPERATOR_R(1.0));
    return true;
}

template<class GasState,bool clearLaminarViscosity=false>
__global__ void computeGasGradientLimiterKernel(GasState* sp,const bool nativeRefinement=false)
{
    if (!ugkp::diagnostics::blockMayProceed(sp->diagnostics)) return;
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if (c>=sp->nCells || !limitGasGradients(*sp,c,nativeRefinement)) return;
    if constexpr(clearLaminarViscosity) sp->nut[c]=GPU_OPERATOR_R(0);
}
