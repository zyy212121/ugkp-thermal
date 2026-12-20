#include "gasBoundary/Definition.H"
#include "ParticleInjectionVelocity.H"
#pragma once
#include "../wall/GpuColdWall1DHandles.cuh"
#include "BoundaryInjectionSequence.H"
#include "ParticleResidentInterval.H"
#include "GpuParticleThermalCarryStorage.cuh"
template<class State,class Real,class Time>
__device__ bool fieldParticleInlet(const State& s,int face,int cell,Time time,
    Real& ux,Real& uy,Real& uz,Real& rate,std::false_type) { return false; }
template<class State,class Real,class Time>
__device__ bool fieldParticleInlet(const State& s,int face,int cell,Time time,
    Real& ux,Real& uy,Real& uz,Real& rate,std::true_type) {
    const auto& view=s.gasBoundaryProgram;
    if(!view.faces||face>=view.count)return false;
    const auto& f=view.faces[face];if(f.solidMode<0)return false;
    using namespace ugkp::boundary;
    const Real eps=f.solidMode==0?s.epsS[cell]:
        Real(evaluate(view,f.function[SolidFraction],time,f.value[SolidFraction]));
    ux=f.uMode==0?s.gasBoundaryUx[face]:f.uMode==1?Real(evaluate(view,f.function[Ux],time,f.value[Ux])):s.gasBoundaryUx[face];
    uy=f.uMode==0?s.gasBoundaryUy[face]:f.uMode==1?Real(evaluate(view,f.function[Uy],time,f.value[Uy])):s.gasBoundaryUy[face];
    uz=f.uMode==0?s.gasBoundaryUz[face]:f.uMode==1?Real(evaluate(view,f.function[Uz],time,f.value[Uz])):s.gasBoundaryUz[face];
    ux=ugkwp::particleInjectionVelocityComponent(s.particleInjectionVelocitySpecified,s.particleInjectionVelocity[0],ux);
    uy=ugkwp::particleInjectionVelocityComponent(s.particleInjectionVelocitySpecified,s.particleInjectionVelocity[1],uy);
    uz=ugkwp::particleInjectionVelocityComponent(s.particleInjectionVelocitySpecified,s.particleInjectionVelocity[2],uz);
    const Real incoming=-(ux*s.Sfx[face]+uy*s.Sfy[face]+uz*s.Sfz[face]);
    rate=(eps>Real(0)?eps:Real(0))*s.rhoSolid*(incoming>Real(0)?incoming:Real(0));
    return true;
}
template<bool timedTheta, bool Dispersion>
__global__ void injectBoundaryParticlesKernel
(
    DeviceState* sp,
    const GPU_OPERATOR_TIME requestedDt,
    const GPU_OPERATOR_TIME requestedSimulationTime,
    const unsigned long long positionSequence=0,
    const bool positionSequenceEnabled=false
)
{
    const auto dt=ugkwp::particleResidentStepDt(*sp,requestedDt);
    const auto simulationTime=ugkwp::particleResidentEndTime(*sp,requestedSimulationTime);
    DeviceState& s = *sp;
    const int j = blockIdx.x*blockDim.x + threadIdx.x;
    if (j >= s.nBoundarySources)
    {
        return;
    }
#if defined(UGKP_DEVELOPMENT_PROBES) && !GPU_OPERATOR_THERMAL
    if (s.sourceInjectedCount != nullptr)
    {
        s.sourceInjectedCount[j] = 0;
    }
#endif
    if (s.particleCapacity <= 0 || s.injectionParcelMass <= GPU_OPERATOR_R(0.0))
    {
        return;
    }

    const int sourceFace = s.sourceFace[j];
    if (sourceFace < 0 || sourceFace >= s.nFaces)
    {
        return;
    }

    const int sourceCell = s.sourceCell[j];
    if (sourceCell < 0 || sourceCell >= s.nCells)
    {
        return;
    }

    GPU_OPERATOR_REAL sourceUx=ugkwp::particleInjectionVelocityComponent(
        s.particleInjectionVelocitySpecified,s.particleInjectionVelocity[0],finiteOr(s.sourceUx[j],GPU_OPERATOR_R(0.0)));
    GPU_OPERATOR_REAL sourceUy=ugkwp::particleInjectionVelocityComponent(
        s.particleInjectionVelocitySpecified,s.particleInjectionVelocity[1],finiteOr(s.sourceUy[j],GPU_OPERATOR_R(0.0)));
    GPU_OPERATOR_REAL sourceUz=ugkwp::particleInjectionVelocityComponent(
        s.particleInjectionVelocitySpecified,s.particleInjectionVelocity[2],finiteOr(s.sourceUz[j],GPU_OPERATOR_R(0.0)));



    GPU_OPERATOR_REAL sourceTheta=s.sourceTheta[j]==GPU_OPERATOR_R(-1.0)?s.theta[sourceCell]:s.sourceTheta[j];
    if constexpr(timedTheta) {
        sourceTheta=GPU_OPERATOR_REAL(ugkp::boundary::evaluate(
            s.gasBoundaryProgram,s.sourceThetaFunction[j],simulationTime,sourceTheta));
    }
    sourceTheta=clampMin(finiteOr(sourceTheta,GPU_OPERATOR_R(0.0)),GPU_OPERATOR_R(0.0));
    GPU_OPERATOR_REAL rate=finiteOr(s.sourceMassRate[j],GPU_OPERATOR_R(0.0));
    fieldParticleInlet(s,sourceFace,sourceCell,simulationTime,
        sourceUx,sourceUy,sourceUz,rate,ugkp::boundary::Capability<DeviceState>{});
    if (rate <= GPU_OPERATOR_R(0.0))
    {
        return;
    }

    const GPU_OPERATOR_REAL injectionParcelMass = s.injectionParcelMass;
    GPU_OPERATOR_REAL available =
        clampMin(finiteOr(s.sourceResidualMass[j], GPU_OPERATOR_R(0.0)), GPU_OPERATOR_R(0.0)) + rate*GPU_OPERATOR_REAL(dt);
    if (available < injectionParcelMass)
    {
        s.sourceResidualMass[j] = available;
        return;
    }

    const int nNew = static_cast<int>(floor(available/injectionParcelMass));
    GPU_OPERATOR_REAL consumed = GPU_OPERATOR_R(0.0);
    int created = 0;

    GPU_OPERATOR_REAL lower=s.particleDiameterMin,scale=s.particleDiameterFallback,upper=s.particleDiameterMax;
#if GPU_OPERATOR_THERMAL
    if(s.diameterRows)
    {
        const double* table=s.diameterTable;
        int lo=0,hi=s.diameterRows-1;
        while(hi-lo>1)
        {
            const int mid=lo+(hi-lo)/2;
            if(simulationTime<table[4*mid]) hi=mid;
            else lo=mid;
        }
        const double* a=table+4*lo;
        const double* b=table+4*hi;
        const double w=lo==hi || simulationTime<=a[0] ? 0.0 :
            simulationTime>=b[0] ? 1.0 : (simulationTime-a[0])/(b[0]-a[0]);
        lower=GPU_OPERATOR_REAL((1-w)*a[1]+w*b[1]);
        scale=GPU_OPERATOR_REAL((1-w)*a[2]+w*b[2]);
        upper=GPU_OPERATOR_REAL((1-w)*a[3]+w*b[3]);
    }
#endif
    for (int k = 0; k < nNew; ++k)
    {
        if (Dispersion && s.particleDynamics.eddySerial[j] >= ugkp::exchange::eddySerialLimit)
        {
            using namespace ugkp::diagnostics;
            recordFatal(s.diagnostics,makeRecord(Code::InvalidIndex,39615,39,0,
                EntityKind::Face,sourceFace,-1,double(s.particleDynamics.eddySerial[j])));
            return;
        }
        if (!reservePackingInlet(s,sourceCell,double(injectionParcelMass))) break;
        const int slot = atomicAdd(s.particleCountDevice, 1);
        if (slot >= s.particleCapacity)
        {
            atomicSub(s.particleCountDevice, 1);
            cancelPackingInlet(s,sourceCell,double(injectionParcelMass));
            break;
        }

        Foam::gpuWall::allocateColdWall1DHandle(s,slot);

        unsigned long long identity = (static_cast<unsigned long long>(j) << 40)
            | (ugkwp::particleInjectionPositionSeed(s,s.rngSeed^0xa54ff53a5f1d36f1ULL,sourceFace,
                double(simulationTime),k,positionSequence,positionSequenceEnabled) >> 33);
        unsigned long long sampleKey=(static_cast<unsigned long long>(j)<<32)
            + static_cast<unsigned long long>(slot);
        if constexpr (Dispersion)
        {
            const auto serial = ugkp::exchange::firstInjectedIdentity + s.particleDynamics.eddySerial[j]++;
            identity = (static_cast<unsigned long long>(j) << 40) | serial;
            sampleKey = identity;
            s.particleDynamics.eddyClock[slot] = 0.0;
        }
        unsigned long long rng = mixSeed(s.rngSeed ^ (0xd1b54a32d192ed03ULL + sampleKey));
        s.px[slot] = finiteOr(s.sourcePx[j], s.Cx[sourceCell]);
        s.py[slot] = finiteOr(s.sourcePy[j], s.Cy[sourceCell]);
        s.pz[slot] = finiteOr(s.sourcePz[j], s.Cz[sourceCell]);
        const auto& geometry = s.boundaryInjection;
        if (geometry.offsets) {
            double x = s.px[slot], y = s.py[slot], z = s.pz[slot];
            const int begin = geometry.offsets[j];
            ugkwp::sampleBoundaryInjection(geometry.triangles,
                begin, begin + geometry.counts[j],
                ugkwp::particleInjectionPositionSeed(s,s.rngSeed,sourceFace,
                    double(simulationTime),k,positionSequence,positionSequenceEnabled),x,y,z);
            s.px[slot] = x; s.py[slot] = y; s.pz[slot] = z;
        }
        s.pux[slot] = sourceUx;
        s.puy[slot] = sourceUy;
        s.puz[slot] = sourceUz;
        s.pT[slot] =
            clampRange(finiteOr(s.sourceT[j], s.TpMin), s.TpMin, s.TpMax);
        resetParticleThermalEnthalpyResidual(s, slot, 0);
        s.pTheta[slot] = sourceTheta;
        resetSeparateContactAge(s, slot, 0);
        s.pd[slot] = sampleDiameterAroundDevice(s, scale, lower, upper, rng);
        s.pm[slot] = injectionParcelMass;
        s.pCellId[slot] = sourceCell;
        s.pStatus[slot] = 1;
#if GPU_OPERATOR_THERMAL
        s.pStuck[slot] = 0;
        s.pStuckFaceId[slot] = -1;
        s.pDepositionArea[slot] = 0.0f;
        s.pContactDuration[slot] = 0.0f;
        s.pContactMaximumArea[slot] = 0.0f;
        s.pContactPeakFraction[slot] = 0.0f;
#ifdef GPU_PAIRED_PARTICLE_HEAT

        if(s.particleContactHeatEpoch)s.particleContactHeatEpoch[slot]=0;
#endif
        ugkp::resetColdWallEnthalpyDatum(s, slot);
        clearColdWallParticleState(s, slot);
#endif
        s.pRng[slot] = rng;
        s.pOrigId[slot] = identity;
        s.particleDynamics.invalidateEddySample(slot);

        consumed += GPU_OPERATOR_REAL(s.pm[slot]);
        ++created;
    }

    s.sourceResidualMass[j] = available - consumed;
#if defined(UGKP_DEVELOPMENT_PROBES) && !GPU_OPERATOR_THERMAL
    if (s.sourceInjectedCount != nullptr)
    {
        s.sourceInjectedCount[j] = created;
    }
#endif
}

inline void launchBoundaryInjection(DeviceState* s,GPU_OPERATOR_TIME dt,GPU_OPERATOR_TIME time,
    cudaStream_t stream,unsigned long long sequence=0,bool useSequence=false)
{
    const int block=independentParticleThreads(s,s->nBoundarySources,s->particleBlockThreads);
    const int grid=(s->nBoundarySources+block-1)/block;
    const auto launch=[&](auto dispersion)
    {
        constexpr bool eddy=decltype(dispersion)::value;
        if(s->sourceThetaFunction)
            injectBoundaryParticlesKernel<true,eddy><<<grid,block,0,stream>>>(s->deviceState,dt,time,sequence,useSequence);
        else
            injectBoundaryParticlesKernel<false,eddy><<<grid,block,0,stream>>>(s->deviceState,dt,time,sequence,useSequence);
    };
    if(s->particleDynamics.dispersion) launch(std::true_type{});
    else launch(std::false_type{});
}
