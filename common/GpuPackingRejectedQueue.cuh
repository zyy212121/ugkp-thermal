#pragma once
#include "GpuTaskDispatch.cuh"
#include <cuda/atomic>
#include <cstring>

constexpr int rejectionSweeps=16;

struct RejectionLimit
{
    double norm, scale;
};

__device__ __forceinline__ RejectionLimit rejectionLimit(const ugkp::PackingBedCell& b,int round)
{
    const double total=b.mobile+b.fixed;
    const auto* x=b.trial;
    const double net=x[0]*x[0]+x[1]*x[1]+x[2]*x[2];
    const double norm=total>0 ? b.trialNorm+net*b.mobile/(total*total) : 0.;
    const double damping=b.opposingWave==round ? 0.5 : 1.;
    return {norm,norm>0 ? fmin(1.,b.trialWork/norm)*damping : 0.};
}

__device__ __forceinline__ void clearRejectionTrial(ugkp::PackingBedCell& b)
{
    b.trial[0]=b.trial[1]=b.trial[2]=b.trialNorm=b.trialWork=0;
}

struct RejectedNormal
{
    double speed;
    GpuReal mass;
    int plane;
};

struct RejectionFrame
{
    double offset, guard;
};

struct RejectionResponse
{
    double cutoff, gain, impulse;
};

__device__ __forceinline__ RejectedNormal loadRejectedNormal(DeviceState& s,int k)
{
    RejectedNormal h;
    memcpy(&h,s.packingParcelKicks+k,sizeof(h));
    return h;
}

__device__ __forceinline__ void storeRejectedNormal(DeviceState& s,int k,const RejectedNormal& h)
{
    static_assert(sizeof(h)<=sizeof(*s.packingParcelKicks));
    memcpy(s.packingParcelKicks+k,&h,sizeof(h));
}

__device__ __forceinline__ double rejectDot(const DeviceState& s,int p,const double* v)
{
    return s.planeNx[p]*v[0]+s.planeNy[p]*v[1]+s.planeNz[p]*v[2];
}

__device__ __forceinline__ void rejectAdd(const DeviceState& s,int p,double* v,double value)
{
    if (s.planeNx[p]) atomicAdd(v,value*s.planeNx[p]);
    if (s.planeNy[p]) atomicAdd(v+1,value*s.planeNy[p]);
    if (s.planeNz[p]) atomicAdd(v+2,value*s.planeNz[p]);
}

__device__ __forceinline__ double rejectMax(const double* v)
{
    return fmax(fabs(v[0]),fmax(fabs(v[1]),fabs(v[2])));
}

__device__ __forceinline__ bool rejectApproaching
(
    const DeviceState& s,int i,int p,double speed,double approach
)
{
    const auto& r=s.reception;
    const auto& src=r.bed[s.pCellId[i]];
    const auto& b=r.bed[s.cellFaceNeighbor[p]];
    const double v[]={s.pux[i],s.puy[i],s.puz[i]};
    const double n[]={s.planeNx[p],s.planeNy[p],s.planeNz[p]};
    const double change=speed-rejectDot(s,p,v);
    const double m=src.mobile+src.fixed;
    double scale=fmax(1.,rejectMax(b.momentum)/(b.mobile+b.fixed));
    for (int l=0;l<3;++l)
        scale=fmax(scale,fabs(v[l]+change*n[l]+(m>0 ? src.impulse[l]/m : 0.)));
    return approach>8*std::numeric_limits<GpuReal>::epsilon()*scale;
}

__device__ __forceinline__ void settleRejectionQueue
(
    DeviceState& s,GpuCooperativeWave wave,int count,int tid,int stride
)
{
    auto& r=s.reception;
    const int sm=min(s.multiprocessorCount,int(gridDim.x));
    const int tile=particleReductionTile(count,blockDim.x,sm,gridDim.x/sm);
    static_assert(sizeof(RejectionFrame)<=sizeof(*s.packingTasks));
    static_assert(sizeof(RejectionResponse)<=packingSectionNodes*sizeof(*s.packingSectionMass));
    auto* frames=reinterpret_cast<RejectionFrame*>(s.packingTasks);
    auto* responses=reinterpret_cast<RejectionResponse*>(s.packingSectionMass);
    auto* speedBound=s.packingTaskFlag;
    int* list=r.crossings+1;
    if (!tid) r.queue[0]=0;
    visitParticleReductionTiles(count,tile,[&](int k){
        const int p=r.next[r.bucket[k+1]];
        if (particleGroupLeader(p))
            cuda::atomic_ref<int,cuda::thread_scope_device>(speedBound[p]).store(-1,cuda::memory_order_relaxed);
    });
    wave.sync();
    visitParticleReductionTiles(count,tile,[&](int k){
        const int i=r.bucket[k+1],p=r.next[i];
        const double v[]={s.pux[i],s.puy[i],s.puz[i]};
        storeRejectedNormal(s,k,{rejectDot(s,p,v),s.pm[i],p});
        double bound=rejectMax(v);
        if (!combineParticleCell<32>(p,[&](unsigned mask,unsigned other){
            bound=fmax(bound,__shfl_sync(mask,bound,other));
        },true)) return;
        if (atomicMax(speedBound+p,__float_as_int(__double2float_ru(bound)))!=-1) return;
        list[GpuTaskCursor{r.queue}.reserve()]=i;
        const int t=s.cellFaceNeighbor[p];
        if (!atomicExch(&r.bed[t].leader,1))
            r.queue[1+GpuTaskCursor{&r.bedWave}.reserve()]=t;
    });
    wave.sync();
    const int nc=r.bedWave,nf=*r.queue;
    auto clear=[&](){
        for (int j=tid;j<nc;j+=stride)
        {
            auto& b=r.bed[r.queue[1+j]];
            clearRejectionTrial(b);
        }
    };
    auto corrected=[&](const RejectedNormal& h){
        if (h.plane<0) return h.speed;
        const auto& f=responses[h.plane];
        return h.speed-f.gain*fmax(0.,h.speed-f.cutoff);
    };
    constexpr double tol=8*std::numeric_limits<GpuReal>::epsilon();
    for (int round=1;round<=rejectionSweeps;++round)
    {
        clear();
        for (int a=tid;a<nf;a+=stride)
        {
            const int i=list[a],p=r.next[i];
            const auto& src=r.bed[s.pCellId[i]];
            const auto& b=r.bed[s.cellFaceNeighbor[p]];
            const double m=src.mobile+src.fixed,total=b.mobile+b.fixed;
            const double recoil=m>0 ? rejectDot(s,p,src.impulse)/m : 0.;
            const double upper=1.+3.*__int_as_float(speedBound[p])+(m>0 ? rejectMax(src.impulse)/m : 0.);
            frames[p]={total>0 && s.pCellId[i]!=s.cellFaceNeighbor[p] ?
                rejectDot(s,p,b.momentum)/total-recoil : INFINITY,
                total>0 ? upper+rejectMax(b.momentum)/total : 0.};
            responses[p].impulse=0.;
        }
        wave.sync();
        bool active=false;
        visitParticleReductionTiles(count,tile,[&](int k){
            auto h=loadRejectedNormal(s,k);
            if (round>1) h.speed=corrected(h);
            const int p=h.plane<0 ? ~h.plane : h.plane;
            const double delta=h.speed-frames[p].offset;
            const bool valid=delta>tol && (delta>tol*(frames[p].guard+fabs(h.speed))
                || rejectApproaching(s,r.bucket[k+1],p,h.speed,delta));
            h.plane=valid ? p : ~p;
            storeRejectedNormal(s,k,h);
            if (!valid) return;
            active=true;
            double x[]={packingMassAsDouble(h.mass)*delta};
            if (reducePackingRecipients(p,x)) atomicAdd(&responses[p].impulse,x[0]);
        });
        if (!wave.any(active,r.bedSweep,round)) break;
        for (int a=tid;a<nf;a+=stride)
        {
            const int p=r.next[list[a]];
            if (responses[p].impulse>0)
                rejectAdd(s,p,r.bed[s.cellFaceNeighbor[p]].predictor,responses[p].impulse);
        }
        wave.sync();
        for (int a=tid;a<nf;a+=stride)
        {
            const int p=r.next[list[a]];
            const auto& b=r.bed[s.cellFaceNeighbor[p]];
            const double total=b.mobile+b.fixed;
            responses[p].cutoff=frames[p].offset+(total>0 ?
                rejectDot(s,p,b.predictor)*b.mobile/(total*total+b.incoming*b.mobile) : 0.);
            responses[p].impulse=0.;
        }
        wave.sync();
        visitParticleReductionTiles(count,tile,[&](int k){
            const auto h=loadRejectedNormal(s,k);
            const int p=h.plane;
            if (p<0) return;
            auto& f=responses[p];
            const double dv=h.speed-f.cutoff;
            if (!(dv>0)) return;
            const double impulse=packingMassAsDouble(h.mass)*dv;
            double x[]={impulse,impulse*dv,impulse*(h.speed-frames[p].offset)};
            if (reducePackingRecipients(p,x))
            {
                auto& b=r.bed[s.cellFaceNeighbor[p]];
                atomicAdd(&f.impulse,x[0]);
                atomicAdd(&b.trialNorm,x[1]);
                atomicAdd(&b.trialWork,x[2]);
            }
        });
        wave.sync();
        for (int a=tid;a<nf;a+=stride)
        {
            const int p=r.next[list[a]];
            if (responses[p].impulse>0)
                rejectAdd(s,p,r.bed[s.cellFaceNeighbor[p]].trial,responses[p].impulse);
        }
        wave.sync();
        for (int a=tid;a<nf;a+=stride)
        {
            const int i=list[a],p=r.next[i];
            auto& src=r.bed[s.pCellId[i]];
            if (responses[p].impulse>0 && rejectDot(s,p,src.trial)<0)
            {
                atomicExch(&src.opposingWave,round);
                atomicExch(&r.bed[s.cellFaceNeighbor[p]].opposingWave,round);
            }
        }
        wave.sync();
        for (int j=tid;j<nc;j+=stride)
        {
            auto& b=r.bed[r.queue[1+j]];
            const double total=b.mobile+b.fixed;
            const auto* x=b.trial;
            const auto limit=rejectionLimit(b,round);
            const double scale=limit.scale;
            b.fluctuationEnergy+=scale*(b.trialWork-0.5*scale*limit.norm);
            b.trialWork=scale;
            for (int l=0;l<3;++l)
            {
                const double added=scale*x[l];
                b.impulse[l]+=added;
                if (added!=0) b.momentum[l]+=added*(b.mobile/total);
                b.trial[l]=added!=0?added/total:0.;
                b.predictor[l]=0;
            }
        }
        wave.sync();
        bool opposing=false;
        for (int a=tid;a<nf;a+=stride)
        {
            const int i=list[a],p=r.next[i];
            auto& src=r.bed[s.pCellId[i]];
            auto& b=r.bed[s.cellFaceNeighbor[p]];
            auto& f=responses[p];
            f.gain=b.trialWork;
            const double j=f.impulse*f.gain;
            const double shift=rejectDot(s,p,src.trial);
            if (j>0 && src.incoming>0)
            {
                rejectAdd(s,p,src.momentum,-j);
                if (shift!=0) atomicAdd(&b.fluctuationEnergy,j*shift);
                opposing|=shift<0;
            }
        }
        if (wave.any(opposing,r.bedSweep,-round))
        {
            visitParticleReductionTiles(count,tile,[&](int k){
                const auto h=loadRejectedNormal(s,k);
                const int p=h.plane;
                if (p<0) return;
                const auto& f=responses[p];
                const double v=f.gain*(h.speed-f.cutoff);
                if (!(v>0)) return;
                auto& src=r.bed[s.pCellId[r.bucket[k+1]]];
                const double shared=rejectDot(s,p,src.trial)+0.5*v;
                double x[]={shared*v*packingMassAsDouble(h.mass)};
                if (shared<0 && reducePackingRecipients(p,x))
                {
                    atomicAdd(&src.fluctuationEnergy,x[0]);
                    atomicAdd(&r.bed[s.cellFaceNeighbor[p]].fluctuationEnergy,-x[0]);
                }
            });
            wave.sync();
        }
    }
    clear();
    visitParticleReductionTiles(count,tile,[&](int k){
        const int i=r.bucket[1+k],p=r.next[i];
        const auto h=loadRejectedNormal(s,k);
        const double v[]={s.pux[i],s.puy[i],s.puz[i]};
        const double dv=rejectDot(s,p,v)-corrected(h);
        if (!(dv>0)) return;
        const int t=s.cellFaceNeighbor[p];
        addPackingMassGroup(&r.bed[t].incidentMass,t,s.pm[i]);
        r.bucket[k+1]=~i;
        const double x=dv*s.planeNx[p],y=dv*s.planeNy[p],z=dv*s.planeNz[p];
        s.pux[i]-=x; s.puy[i]-=y; s.puz[i]-=z;
        s.puxOld[i]-=x; s.puyOld[i]-=y; s.puzOld[i]-=z;
    });
}
