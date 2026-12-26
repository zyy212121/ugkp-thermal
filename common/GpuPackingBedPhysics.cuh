#pragma once
#include "GpuParticleCellReduction.cuh"
#include "ParticleResidentInterval.H"
#include "GpuPackingMassGrid.cuh"

template<int N>
__device__ __forceinline__ bool reducePackingRecipients(int c,double (&v)[N],bool dense=false)
{
    return combineParticleCell<32>(c,[&](unsigned mask,int lane)
    {
        #pragma unroll
        for (int j=0;j<N;++j) v[j]+=__shfl_sync(mask,v[j],lane);
    },dense);
}

__device__ inline void addPackingBedMoments(ugkp::PackingBedCell& bed,const double* x)
{
    atomicAdd(&bed.mobile,x[0]);
    for(int a=0;a<3;++a) atomicAdd(&bed.momentum[a],x[a+1]);
}

__device__ inline double packingBedThetaIncrement(const ugkp::PackingBedCell& bed)
{
    return (2.0/3.0)*fmax(0.,bed.fluctuationEnergy)/(bed.mobile+bed.incidentMass);
}

__device__ inline double packingNormalImpulse(const ugkp::PackingBedCell& bed,const double* normal)
{
    return bed.impulse[0]*normal[0]+bed.impulse[1]*normal[1]+bed.impulse[2]*normal[2];
}

// With a single local reaction, round the net velocity once. Otherwise
// two large, nearly cancelling stores can swallow a small outward kick.
__device__ inline void packingOwnRecoil(ugkp::PackingBedCell& bed,int i,const double* j,double scale)
{
    bed.leader=i+1;
    for (int a=0;a<3;++a) bed.predictor[a]=scale*j[a];
}

// Reproduce the incident and bed velocity stores in their actual order.
__device__ inline double packingPressureMidpoint(GpuReal u,GpuReal old,double dv,double recoil,GpuReal shift)
{
    const GpuReal a=GpuReal(GpuReal(old-dv)+recoil);
    const GpuReal b=GpuReal(GpuReal(u-dv)+recoil);
    return 0.5*flightVelocitySum(a,b,shift);
}

// The normal projection can lose a tangential cancellation from the
// approved kick. Bound this contact (including its own recoil) before
// booking work or momentum. Other parcels' reactions remain bed motion.
template<bool Joint>
__device__ __forceinline__ double packingSafePressure
(
    const DeviceState& s,int i,int c,GpuTime dt,int paid,const PackingPressureFaces* faces,
    double amount,double m,double own,const double* direction,const double* reaction,double direct=1.,
    const double* prior=nullptr
)
{
    const int begin=s.cellPlaneStart[c],end=begin+s.cellPlaneCount[c];
    const auto tol=cellClassificationTolerance(s,c);
    const auto free=Joint ? faces->free : packingEndpoint(s,{i,0,0,0},dt,0);
    const auto shift=particleFlightShift(s,i);
    for (int attempt=0;attempt<3;++attempt)
    {
        double dv[3],recoil[3];
        for (int a=0;a<3;++a)
        {
            dv[a]=Joint ? (amount*direct)*direction[a]/m : (amount/m*direct)*direction[a];
            recoil[a]=own>0 ? ((Joint && prior ? prior[a] : 0.)+amount*reaction[a])/own : 0;
        }
        const PackingEndpoint actual={
            s.px[i]+dt*packingPressureMidpoint(s.pux[i],s.puxOld[i],dv[0],recoil[0],shift.x),
            s.py[i]+dt*packingPressureMidpoint(s.puy[i],s.puyOld[i],dv[1],recoil[1],shift.y),
            s.pz[i]+dt*packingPressureMidpoint(s.puz[i],s.puzOld[i],dv[2],recoil[2],shift.z)};
        double fraction=1;
        for (int p=begin;p<end;++p)
        {
            if (!Joint && p==paid) continue;
            auto d0=packingDistance(s,p,free);
            const auto d1=packingDistance(s,p,actual);
            if ((d0>tol)==(d1>tol)) continue;
            if constexpr (Joint)
            {
                if ((d0>tol)!=(packingDistance(s,p,faces->trial)>tol)) continue;
                if (paid>=0 && (paid==p || packingSamePlane(s,p,paid))) continue;
                if (prior && own>0)
                {
                    const PackingEndpoint base={
                        s.px[i]+dt*packingPressureMidpoint(s.pux[i],s.puxOld[i],0.,prior[0]/own,shift.x),
                        s.py[i]+dt*packingPressureMidpoint(s.puy[i],s.puyOld[i],0.,prior[1]/own,shift.y),
                        s.pz[i]+dt*packingPressureMidpoint(s.puz[i],s.puzOld[i],0.,prior[2]/own,shift.z)};
                    d0=packingDistance(s,p,base);
                    if ((d0>tol)==(d1>tol)) continue;
                }
            }
            else if (paid>=0 && packingSamePlane(s,p,paid)) continue;
            // Back off from the first unpaid crossing. Recheck after
            // rounding, with one conservative retry at a tie.
            fraction=fmin(fraction,attempt ? 0.5 :
                (tol-d0)/(d1-d0)*(1-8*std::numeric_limits<GpuReal>::epsilon()));
        }
        if (fraction==1) return amount;
        if (!(fraction>0)) break;
        amount*=fraction;
    }
    return 0;
}
