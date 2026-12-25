#pragma once

#include "gasTransport/GasGeometryValidation.H"
#include "gasTransport/SpeciesBalance.H"

struct PeriodicFluxPair
{
    int first, second;

    template<class State>
    __device__ bool select(const State& s)
    {
        const unsigned local=blockIdx.x*blockDim.x+threadIdx.x;
        if(local>=static_cast<unsigned>(s.nFaces-s.nInternalFaces))return false;
        first=s.nInternalFaces+int(local);
        second=s.facePeriodicPair?s.facePeriodicPair[first]:s.nFaces;
        if(second>=s.nFaces)
        {
            if(!ugkwp::gasRecordFaceFailure(s,first,ugkwp::GasTransportCode::InvalidStorage))asm("trap;");
            return false;
        }
        return first<second;
    }

    template<class R>
    __device__ R average(const R* flux) const
    {
        return R(.5)*(flux[first]-flux[second]);
    }

    template<class R>
    __device__ void publish(R* flux,R value) const
    {
        flux[first]=value;
        flux[second]=-value;
    }

    template<class State>
    __device__ void nonFinite(const State& s) const
    {
        ugkwp::gasRecordFaceFailure(s,first,ugkwp::GasTransportCode::NonFiniteState);
        ugkwp::gasRecordFaceFailure(s,second,ugkwp::GasTransportCode::NonFiniteState);
    }
};

template<class GasState>
__global__ void enforcePeriodicGasFluxAntisymmetryKernel(GasState* sp)
{
    if(!ugkp::diagnostics::blockMayProceed(sp->diagnostics))return;
    auto& s=*sp;
    PeriodicFluxPair faces{};
    if(!faces.select(s))return;

    using R=GPU_OPERATOR_REAL;
    const R mass=faces.average(s.gasPhiRho);
    const R x=faces.average(s.gasPhiRhoUx);
    const R y=faces.average(s.gasPhiRhoUy);
    const R z=faces.average(s.gasPhiRhoUz);
    const R energy=faces.average(s.gasPhiRhoE);
    if(!ugkwp::gasFinite(mass)||!ugkwp::gasFinite(x)||!ugkwp::gasFinite(y)
        ||!ugkwp::gasFinite(z)||!ugkwp::gasFinite(energy))
    {
        faces.nonFinite(s);
        return;
    }

    constexpr int N=ugkwp::GasStateTraits<GasState>::speciesCount;
    if constexpr(N>0)
    {
        if(ugkwp::mixtureGasActive(s))
        {
            const int f=faces.first,g=faces.second;
            const R mf=s.gasPhiRho[f],mg=s.gasPhiRho[g];
            R value[N],sumF=0,sumG=0,magF=0,magG=0,sum=0,mag=0;
            for(int k=0;k<N;++k)
            {
                const auto* flux=s.gasSpecies.flux+k*s.nFaces;
                value[k]=faces.average(flux);
                if(!ugkwp::gasFinite(value[k]))
                {
                    faces.nonFinite(s);
                    return;
                }
                sumF+=flux[f];magF+=fabs(flux[f]);
                sumG+=flux[g];magG+=fabs(flux[g]);
                sum+=value[k];mag+=fabs(value[k]);
            }
            const R boundF=ugkwp::speciesFluxTolerance<N>(mf,magF);
            const R boundG=ugkwp::speciesFluxTolerance<N>(mg,magG);
            const R bound=ugkwp::speciesFluxTolerance<N>(mass,mag);
            bool valid=ugkwp::gasFinite(magF)&&ugkwp::gasFinite(magG)&&ugkwp::gasFinite(mag)
                &&fabs(sumF-mf)<=boundF&&fabs(sumG-mg)<=boundG&&ugkwp::gasFinite(sum);
            if(valid && fabs(sum-mass)>bound)
            {
                const R allowance=R(.5)*(boundF+boundG)+bound;
                valid=fabs(sum-mass)<=allowance && ugkwp::reconcileSpeciesFlux(
                    value,mass,allowance,s.gasSpecies.rho,s.nCells,s.faceOwner[f],s.faceOwner[g]);
            }
            if(!valid)
            {
                using namespace ugkp::diagnostics;
                recordWarning(s.diagnostics,makeRecord(Code::ConservationResidual,2671,31,0,
                    EntityKind::Face,f,-1,sum,mass,sum,Quantity::Conservation));
            }
            for(int k=0;k<N;++k)faces.publish(s.gasSpecies.flux+k*s.nFaces,value[k]);
        }
    }
    faces.publish(s.gasPhiRho,mass);
    faces.publish(s.gasPhiRhoUx,x);
    faces.publish(s.gasPhiRhoUy,y);
    faces.publish(s.gasPhiRhoUz,z);
    faces.publish(s.gasPhiRhoE,energy);
}

template<class GasState>
__global__ void enforcePeriodicSstFluxAntisymmetryKernel(GasState* sp)
{
    if(!ugkp::diagnostics::blockMayProceed(sp->diagnostics))return;
    auto& s=*sp;
    PeriodicFluxPair faces{};
    if(!faces.select(s))return;
    faces.publish(s.sstPhiRhoK,faces.average(s.sstPhiRhoK));
    faces.publish(s.sstPhiRhoOmega,faces.average(s.sstPhiRhoOmega));
}
